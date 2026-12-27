import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv
from backend.database import load_dataframe, save_dataframe

try:
    import streamlit as st
except Exception:
    st = None

load_dotenv()


def _get_key(name: str) -> str | None:
    if st is not None:
        try:
            if name in st.secrets and str(st.secrets[name]).strip():
                return str(st.secrets[name]).strip()
        except Exception:
            pass
    val = os.getenv(name)
    return val.strip() if isinstance(val, str) and val.strip() else None


API_FOOTBALL_KEY = _get_key("API_FOOTBALL_KEY")
FOOTBALL_DATA_API_KEY = _get_key("FOOTBALL_DATA_API_KEY")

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
    apifb_key = _get_key("API_FOOTBALL_KEY") or API_FOOTBALL_KEY
    fd_key = _get_key("FOOTBALL_DATA_API_KEY") or FOOTBALL_DATA_API_KEY
    if provider == "api_football":
        return {"x-apisports-key": apifb_key or ""}
    return {"X-Auth-Token": fd_key or ""}


def fetch_with_fallback(endpoint_apifb: str, params_apifb: dict, endpoint_fd: str, params_fd: dict | None = None):
    apifb_key = _get_key("API_FOOTBALL_KEY") or API_FOOTBALL_KEY
    fd_key = _get_key("FOOTBALL_DATA_API_KEY") or FOOTBALL_DATA_API_KEY
    errors = []

    if apifb_key:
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
                errors.append(f"API-Football vuota/errori: {data.get('errors')}")
            else:
                errors.append(f"API-Football HTTP {resp.status_code}")
        except requests.RequestException as exc:
            errors.append(f"API-Football rete: {exc}")

    if fd_key:
        try:
            resp = requests.get(
                f"{FOOTBALL_DATA_URL}{endpoint_fd}",
                headers=get_headers("football_data"),
                params=params_fd or {},
                timeout=15,
            )
            resp.raise_for_status()
            return "football_data", resp.json()
        except requests.RequestException as exc:
            errors.append(f"Football-Data: {exc}")

    raise RuntimeError(" | ".join(errors) or "Nessuna chiave API valida configurata.")


def fixtures_to_dataframe(provider: str, data: dict, league_name: str) -> pd.DataFrame:
    rows = []
    if provider == "api_football":
        for item in data.get("response") or []:
            fixture = item.get("fixture") or {}
            teams = item.get("teams") or {}
            goals = item.get("goals") or {}
            status_obj = fixture.get("status") or {}
            rows.append({
                "fixture_id": fixture.get("id"),
                "date": fixture.get("date"),
                "league": league_name,
                "home_team": (teams.get("home") or {}).get("name"),
                "away_team": (teams.get("away") or {}).get("name"),
                "home_goals": goals.get("home"),
                "away_goals": goals.get("away"),
                "status": str(status_obj.get("short") or "").strip().upper(),
                "source": "api_football",
            })
    else:
        for match in data.get("matches") or []:
            score = match.get("score") or {}
            ft = score.get("fullTime") or {}
            rows.append({
                "fixture_id": match.get("id"),
                "date": match.get("utcDate"),
                "league": league_name,
                "home_team": (match.get("homeTeam") or {}).get("name"),
                "away_team": (match.get("awayTeam") or {}).get("name"),
                "home_goals": ft.get("home"),
                "away_goals": ft.get("away"),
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
        for block in data.get("response") or []:
            league_obj = block.get("league") or {}
            for group in league_obj.get("standings") or []:
                for entry in group or []:
                    team = entry.get("team") or {}
                    all_st = entry.get("all") or {}
                    home_st = entry.get("home") or {}
                    away_st = entry.get("away") or {}
                    gf = float(((all_st.get("goals") or {}).get("for")) or 0)
                    ga = float(((all_st.get("goals") or {}).get("against")) or 0)
                    mp = int(all_st.get("played") or 0)
                    rows.append({
                        "team": team.get("name"),
                        "league": league_name,
                        "matches": mp,
                        "W": int(all_st.get("win") or 0),
                        "D": int(all_st.get("draw") or 0),
                        "L": int(all_st.get("lose") or 0),
                        "Pts": int(entry.get("points") or 0),
                        "GD": int(entry.get("goalsDiff") if entry.get("goalsDiff") is not None else (gf - ga)),
                        "gf": gf,
                        "ga": ga,
                        "home_gf": float(((home_st.get("goals") or {}).get("for")) or 0),
                        "home_ga": float(((home_st.get("goals") or {}).get("against")) or 0),
                        "away_gf": float(((away_st.get("goals") or {}).get("for")) or 0),
                        "away_ga": float(((away_st.get("goals") or {}).get("against")) or 0),
                        "gf_pg": round(gf / mp, 2) if mp else 0.0,
                        "ga_pg": round(ga / mp, 2) if mp else 0.0,
                    })
    else:
        for table in data.get("standings") or []:
            if table.get("type") != "TOTAL":
                continue
            for entry in table.get("table") or []:
                team = entry.get("team") or {}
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
                    "GD": int(entry.get("goalDifference") if entry.get("goalDifference") is not None else (gf - ga)),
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


def update_all_data(season: int = 2026, sleep_seconds: float = 1.5):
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
            else:
                results[league_name] = f"Vuoto ({provider})"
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

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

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
