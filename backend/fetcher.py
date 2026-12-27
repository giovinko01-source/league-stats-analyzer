import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv
from backend.database import load_dataframe, save_dataframe

load_dotenv()

API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY")
FOOTBALL_DATA_API_KEY = os.getenv("FOOTBALL_DATA_API_KEY")

API_FOOTBALL_URL = "https://v3.football.api-sports.io"
FOOTBALL_DATA_URL = "https://api.football-data.org/v4"

UPCOMING_STATUSES = {"NS", "TBD", "SCHEDULED", "TIMED", "NOT STARTED"}
FINISHED_STATUSES = {"FT", "AET", "PEN", "FINISHED"}

LEAGUE_CONFIG = {
    "Serie A": {"apifb_id": 135, "fd_code": "SA"},
    "Premier League": {"apifb_id": 39, "fd_code": "PL"},
    "La Liga": {"apifb_id": 140, "fd_code": "PD"},
    "Bundesliga": {"apifb_id": 78, "fd_code": "BL1"},
    "Ligue 1": {"apifb_id": 61, "fd_code": "FL1"},
    "Eredivisie": {"apifb_id": 88, "fd_code": "DED"},
    "Champions League": {"apifb_id": 2, "fd_code": "CL"},
}


def get_headers(provider: str = "api_football") -> dict:
    if provider == "api_football":
        return {"x-apisports-key": API_FOOTBALL_KEY}
    return {"X-Auth-Token": FOOTBALL_DATA_API_KEY}


def fetch_with_fallback(endpoint_apifb: str, params_apifb: dict, endpoint_fd: str, params_fd: dict | None = None):
    if API_FOOTBALL_KEY:
        try:
            resp = requests.get(
                f"{API_FOOTBALL_URL}{endpoint_apifb}",
                headers=get_headers("api_football"),
                params=params_apifb,
                timeout=15,
            )
            if resp.status_code == 200:
                data = resp.json()
                if not data.get("errors") and data.get("response"):
                    return "api_football", data
        except requests.RequestException as exc:
            print(f"[DEBUG] Errore di rete API-Football: {exc}")

    if FOOTBALL_DATA_API_KEY:
        resp = requests.get(
            f"{FOOTBALL_DATA_URL}{endpoint_fd}",
            headers=get_headers("football_data"),
            params=params_fd or {},
            timeout=15,
        )
        resp.raise_for_status()
        return "football_data", resp.json()

    raise RuntimeError("Nessuna chiave API valida configurata o entrambi gli endpoint hanno fallito.")


def fixtures_to_dataframe(provider: str, data: dict, league_name: str) -> pd.DataFrame:
    rows = []
    if provider == "api_football":
        for item in data.get("response", []):
            fixture = item.get("fixture", {})
            teams = item.get("teams", {})
            goals = item.get("goals", {})
            rows.append({
                "fixture_id": fixture.get("id"),
                "date": fixture.get("date"),
                "league": league_name,
                "home_team": teams.get("home", {}).get("name"),
                "away_team": teams.get("away", {}).get("name"),
                "home_goals": goals.get("home"),
                "away_goals": goals.get("away"),
                "status": str(fixture.get("status", {}).get("short") or "").strip().upper(),
                "source": "api_football",
            })
    else:
        for match in data.get("matches", []):
            score = match.get("score", {}).get("fullTime", {})
            rows.append({
                "fixture_id": match.get("id"),
                "date": match.get("utcDate"),
                "league": league_name,
                "home_team": match.get("homeTeam", {}).get("name"),
                "away_team": match.get("awayTeam", {}).get("name"),
                "home_goals": score.get("home"),
                "away_goals": score.get("away"),
                "status": str(match.get("status") or "").strip().upper(),
                "source": "football_data",
            })

    df = pd.DataFrame(rows)
    if not df.empty and "date" in df.columns:
        df["_dt"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
        df = df.sort_values(by="_dt", ascending=True, na_position="last").drop(columns=["_dt"]).reset_index(drop=True)
    return df


def standings_to_dataframe(provider: str, data: dict, league_name: str) -> pd.DataFrame:
    rows = []
    if provider == "api_football":
        for block in data.get("response", []):
            league_obj = block.get("league", {})
            for group in league_obj.get("standings", []):
                for entry in group:
                    team = entry.get("team", {})
                    all_st = entry.get("all", {})
                    home_st = entry.get("home", {})
                    away_st = entry.get("away", {})
                    gf = float(all_st.get("goals", {}).get("for") or 0)
                    ga = float(all_st.get("goals", {}).get("against") or 0)
                    mp = int(all_st.get("played") or 0)
                    rows.append({
                        "team": team.get("name"),
                        "league": league_name,
                        "matches": mp,
                        "W": int(all_st.get("win") or 0),
                        "D": int(all_st.get("draw") or 0),
                        "L": int(all_st.get("lose") or 0),
                        "Pts": int(entry.get("points") or 0),
                        "GD": int(entry.get("goalsDiff") or (gf - ga)),
                        "gf": gf,
                        "ga": ga,
                        "home_gf": float(home_st.get("goals", {}).get("for") or 0),
                        "home_ga": float(home_st.get("goals", {}).get("against") or 0),
                        "away_gf": float(away_st.get("goals", {}).get("for") or 0),
                        "away_ga": float(away_st.get("goals", {}).get("against") or 0),
                        "gf_pg": round(gf / mp, 2) if mp else 0.0,
                        "ga_pg": round(ga / mp, 2) if mp else 0.0,
                    })
    else:
        for table in data.get("standings", []):
            if table.get("type") != "TOTAL":
                continue
            for entry in table.get("table", []):
                team = entry.get("team", {})
                mp = int(entry.get("playedGames") or 0)
                gf = float(entry.get("goalsFor") or 0)
                ga = float(entry.get("goalsAgainst") or 0)
                rows.append({
                    "team": team.get("name"),
                    "league": league_name,
                    "matches": mp,
                    "W": int(entry.get("won") or 0),
                    "D": int(entry.get("draw") or 0),
                    "L": int(entry.get("lost") or 0),
                    "Pts": int(entry.get("points") or 0),
                    "GD": int(entry.get("goalDifference") or (gf - ga)),
                    "gf": gf,
                    "ga": ga,
                    "gf_pg": round(gf / mp, 2) if mp else 0.0,
                    "ga_pg": round(ga / mp, 2) if mp else 0.0,
                })
    return pd.DataFrame(rows)


def build_teams_from_fixtures(fixtures_df: pd.DataFrame, league_name: str) -> pd.DataFrame:
    if fixtures_df is None or fixtures_df.empty:
        return pd.DataFrame()
    work = fixtures_df[fixtures_df["status"].isin(FINISHED_STATUSES)].copy()
    if work.empty:
        return pd.DataFrame()

    stats: dict[str, dict] = {}

    def _ensure(name: str) -> dict:
        if name not in stats:
            stats[name] = {
                "team": name, "league": league_name, "matches": 0,
                "W": 0, "D": 0, "L": 0, "Pts": 0, "GD": 0,
                "gf": 0.0, "ga": 0.0, "home_gf": 0.0, "home_ga": 0.0,
                "away_gf": 0.0, "away_ga": 0.0,
            }
        return stats[name]

    for _, r in work.iterrows():
        h, a = str(r.get("home_team") or "").strip(), str(r.get("away_team") or "").strip()
        if not h or not a or pd.isna(r.get("home_goals")) or pd.isna(r.get("away_goals")):
            continue
        hg, ag = float(r["home_goals"]), float(r["away_goals"])
        hs, as_ = _ensure(h), _ensure(a)
        hs["matches"] += 1
        as_["matches"] += 1
        hs["gf"] += hg
        hs["ga"] += ag
        hs["home_gf"] += hg
        hs["home_ga"] += ag
        as_["gf"] += ag
        as_["ga"] += hg
        as_["away_gf"] += ag
        as_["away_ga"] += hg
        if hg > ag:
            hs["W"] += 1; hs["Pts"] += 3; as_["L"] += 1
        elif hg < ag:
            as_["W"] += 1; as_["Pts"] += 3; hs["L"] += 1
        else:
            hs["D"] += 1; as_["D"] += 1; hs["Pts"] += 1; as_["Pts"] += 1

    rows = []
    for d in stats.values():
        mp = d["matches"]
        d["GD"] = int(d["gf"] - d["ga"])
        d["gf_pg"] = round(d["gf"] / mp, 2) if mp else 0.0
        d["ga_pg"] = round(d["ga"] / mp, 2) if mp else 0.0
        rows.append(d)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(by=["Pts", "GD", "gf"], ascending=False).reset_index(drop=True)


def update_all_data(season: int = 2026):
    results = {}
    existing_fixtures = load_dataframe("fixtures")
    existing_teams = load_dataframe("teams_stats")

    fixtures_by_league: dict[str, pd.DataFrame] = {}
    if not existing_fixtures.empty and "league" in existing_fixtures.columns:
        for lg, grp in existing_fixtures.groupby("league"):
            fixtures_by_league[str(lg).strip()] = grp.reset_index(drop=True)

    teams_by_league: dict[str, pd.DataFrame] = {}
    if not existing_teams.empty and "league" in existing_teams.columns:
        for lg, grp in existing_teams.groupby("league"):
            teams_by_league[str(lg).strip()] = grp.reset_index(drop=True)

    for league_name, cfg in LEAGUE_CONFIG.items():
        fix_ok = False
        try:
            provider, data = fetch_with_fallback(
                endpoint_apifb="/fixtures",
                params_apifb={"league": cfg["apifb_id"], "season": season},
                endpoint_fd=f"/competitions/{cfg['fd_code']}/matches",
                params_fd={"season": season},
            )
            df_fix = fixtures_to_dataframe(provider, data, league_name)
            if not df_fix.empty:
                safe_tbl = league_name.lower().replace(" ", "_")
                save_dataframe(df_fix, safe_tbl)
                fixtures_by_league[league_name] = df_fix
                fix_ok = True
                results[league_name] = f"OK ({provider}, {len(df_fix)} match)"
        except Exception as exc:
            results[league_name] = f"ERRORE match: {exc}"

        try:
            st_provider, st_data = fetch_with_fallback(
                endpoint_apifb="/standings",
                params_apifb={"league": cfg["apifb_id"], "season": season},
                endpoint_fd=f"/competitions/{cfg['fd_code']}/standings",
                params_fd={"season": season},
            )
            df_teams = standings_to_dataframe(st_provider, st_data, league_name)
            if not df_teams.empty:
                teams_by_league[league_name] = df_teams
                results[league_name] = results.get(league_name, "") + f" | classifica OK ({len(df_teams)} squadre)"
        except Exception:
            if fix_ok:
                derived = build_teams_from_fixtures(fixtures_by_league[league_name], league_name)
                if not derived.empty:
                    teams_by_league[league_name] = derived
                    results[league_name] = results.get(league_name, "") + f" | classifica da match ({len(derived)})"

        time.sleep(6.5)

    if fixtures_by_league:
        combined_fix = pd.concat(list(fixtures_by_league.values()), ignore_index=True)
        if "date" in combined_fix.columns:
            combined_fix["_dt"] = pd.to_datetime(combined_fix["date"], errors="coerce", utc=True)
            combined_fix = (
                combined_fix.sort_values(by="_dt", ascending=True, na_position="last")
                .drop(columns=["_dt"])
                .reset_index(drop=True)
            )
        save_dataframe(combined_fix, "fixtures")

    if teams_by_league:
        combined_teams = pd.concat(list(teams_by_league.values()), ignore_index=True)
        save_dataframe(combined_teams, "teams_stats")

    return results
