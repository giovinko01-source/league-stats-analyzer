import os
import re
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import streamlit as st

from backend.database import load_dataframe, save_dataframe

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

LEAGUE_CONFIG = {
    "Serie A": {"fd": "SA", "api_football": 135, "football_data_org": "SA"},
    "Premier League": {"fd": "PL", "api_football": 39, "football_data_org": "PL"},
    "La Liga": {"fd": "PD", "api_football": 140, "football_data_org": "PD"},
    "Bundesliga": {"fd": "BL1", "api_football": 78, "football_data_org": "BL1"},
    "Ligue 1": {"fd": "FL1", "api_football": 61, "football_data_org": "FL1"},
    "Eredivisie": {"fd": "DED", "api_football": 88, "football_data_org": "DED"},
    "Champions League": {"fd": "CL", "api_football": 2, "football_data_org": "CL"},
}

DIV_TO_LEAGUE = {
    "I1": "Serie A",
    "E0": "Premier League",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "F1": "Ligue 1",
    "N1": "Eredivisie",
    "CL": "Champions League",
    "UCL": "Champions League",
}


def normalize_league_name(name: str, fallback: str = "Altro") -> str:
    s = re.sub(r"\s+", " ", str(name or "").strip())
    if not s or s.lower() in ("none", "nan", "null", "importato"):
        return fallback
    low = re.sub(r"[_\-]+", " ", s.lower())
    low = re.sub(r"\s+", " ", low).strip()
    if low.upper() in DIV_TO_LEAGUE:
        return DIV_TO_LEAGUE[low.upper()]
    rules = (
        (("champions", "ucl", "uefa champions"), "Champions League"),
        (("serie a", "seri a", "seriea", "lega serie a"), "Serie A"),
        (("premier league", "premier", "epl"), "Premier League"),
        (("bundesliga", "bundes"), "Bundesliga"),
        (("la liga", "laliga", "primera division", "liga"), "La Liga"),
        (("ligue 1", "ligue1", "ligue"), "Ligue 1"),
        (("eredivisie", "ered"), "Eredivisie"),
    )
    for keys, target in rules:
        if any(k in low for k in keys):
            return target
    return s


def _get_secret(key: str) -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return str(os.getenv(key, "")).strip()


def _current_season_code() -> str:
    now = datetime.now(timezone.utc)
    start_year = now.year if now.month >= 7 else now.year - 1
    y1 = str(start_year)[-2:]
    y2 = str(start_year + 1)[-2:]
    return f"{y1}{y2}"


def _fetch_football_data_org_fixtures(days_ahead: int = 14) -> pd.DataFrame:
    token = _get_secret("FOOTBALL_DATA_API_KEY") or _get_secret("FOOTBALL_DATA_TOKEN")
    if not token:
        return pd.DataFrame()

    headers = {"X-Auth-Token": token}
    date_from = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    date_to = (datetime.now(timezone.utc) + timedelta(days=days_ahead)).strftime("%Y-%m-%d")
    rows = []

    for league_name, cfg in LEAGUE_CONFIG.items():
        code = cfg["football_data_org"]
        url = f"https://api.football-data.org/v4/competitions/{code}/matches"
        try:
            resp = requests.get(
                url,
                headers=headers,
                params={"dateFrom": date_from, "dateTo": date_to},
                timeout=20,
            )
            if resp.status_code != 200:
                continue
            matches = resp.json().get("matches", [])
            for m in matches:
                home = (m.get("homeTeam") or {}).get("name") or ""
                away = (m.get("awayTeam") or {}).get("name") or ""
                utc_date = str(m.get("utcDate") or "")[:10]
                status = str(m.get("status") or "SCHEDULED").upper()
                ft = ((m.get("score") or {}).get("fullTime") or {})
                if home and away:
                    rows.append({
                        "league": league_name,
                        "date": utc_date,
                        "home_team": home,
                        "away_team": away,
                        "status": status,
                        "FTHG": ft.get("home"),
                        "FTAG": ft.get("away"),
                    })
        except Exception:
            continue

    return pd.DataFrame(rows)


def _fetch_football_data_csv_standings() -> tuple[pd.DataFrame, pd.DataFrame]:
    season = _current_season_code()
    fix_frames = []
    team_rows = []

    for league_name, cfg in LEAGUE_CONFIG.items():
        code = cfg["fd"]
        if code == "CL":
            continue
        url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
        try:
            df = pd.read_csv(url)
        except Exception:
            continue
        if df.empty or not {"HomeTeam", "AwayTeam"}.issubset(df.columns):
            continue

        w = df.copy()
        w["league"] = league_name
        dt = pd.to_datetime(w["Date"], errors="coerce", dayfirst=True) if "Date" in w.columns else pd.NaT
        w["date"] = dt.dt.strftime("%Y-%m-%d") if hasattr(dt, "dt") else ""
        w["status"] = "FT"
        keep = [
            c for c in [
                "league", "date", "HomeTeam", "AwayTeam", "status",
                "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST",
                "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR",
                "AvgH", "AvgD", "AvgA",
            ]
            if c in w.columns
        ]
        fx = w[keep].rename(columns={"HomeTeam": "home_team", "AwayTeam": "away_team"})
        fix_frames.append(fx)

        teams = sorted(set(w["HomeTeam"].dropna().astype(str)) | set(w["AwayTeam"].dropna().astype(str)))
        ftr = w["FTR"].astype(str).str.strip().str.upper() if "FTR" in w.columns else pd.Series("", index=w.index)
        for t in teams:
            hm = w["HomeTeam"].astype(str) == t
            am = w["AwayTeam"].astype(str) == t
            mp = int(hm.sum() + am.sum())
            if mp == 0:
                continue
            wins = int((hm & (ftr == "H")).sum() + (am & (ftr == "A")).sum())
            draws = int((hm & (ftr == "D")).sum() + (am & (ftr == "D")).sum())
            losses = mp - wins - draws
            gf = float(pd.to_numeric(w.loc[hm, "FTHG"], errors="coerce").fillna(0).sum() + pd.to_numeric(w.loc[am, "FTAG"], errors="coerce").fillna(0).sum())
            ga = float(pd.to_numeric(w.loc[hm, "FTAG"], errors="coerce").fillna(0).sum() + pd.to_numeric(w.loc[am, "FTHG"], errors="coerce").fillna(0).sum())
            team_rows.append({
                "team": t,
                "league": league_name,
                "matches": mp,
                "W": wins,
                "D": draws,
                "L": losses,
                "Pts": wins * 3 + draws,
                "GD": gf - ga,
                "gf": gf,
                "ga": ga,
            })

    fix_df = pd.concat(fix_frames, ignore_index=True) if fix_frames else pd.DataFrame()
    teams_df = pd.DataFrame(team_rows)
    return fix_df, teams_df


def _safe_load(name: str) -> pd.DataFrame:
    try:
        df = load_dataframe(name)
        return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def update_all_data() -> dict:
    summary = {"fixtures": 0, "teams": 0, "source": "none"}

    fd_fix, fd_teams = _fetch_football_data_csv_standings()
    api_fix = _fetch_football_data_org_fixtures(days_ahead=14)

    existing_fix = _safe_load("fixtures")
    if not existing_fix.empty and "league" in existing_fix.columns:
        existing_fix = existing_fix.copy()
        existing_fix["league"] = existing_fix["league"].apply(normalize_league_name)

    combined_fix = pd.concat(
        [d for d in (existing_fix, fd_fix, api_fix) if d is not None and not d.empty],
        ignore_index=True,
    )
    if not combined_fix.empty:
        combined_fix["league"] = combined_fix["league"].apply(normalize_league_name)
        dedup_cols = [c for c in ("league", "date", "home_team", "away_team") if c in combined_fix.columns]
        if dedup_cols:
            combined_fix = combined_fix.drop_duplicates(dedup_cols, keep="last").reset_index(drop=True)
        save_dataframe(combined_fix, "fixtures")
        summary["fixtures"] = len(combined_fix)
        summary["source"] = "football-data+api" if not api_fix.empty else "football-data"

    if not fd_teams.empty:
        existing_teams = _safe_load("teams_stats")
        if not existing_teams.empty and "league" in existing_teams.columns:
            existing_teams = existing_teams.copy()
            existing_teams["league"] = existing_teams["league"].apply(normalize_league_name)
        merged_teams = pd.concat(
            [d for d in (existing_teams, fd_teams) if d is not None and not d.empty],
            ignore_index=True,
        )
        merged_teams["league"] = merged_teams["league"].apply(normalize_league_name)
        if {"team", "league"}.issubset(merged_teams.columns):
            merged_teams = merged_teams.drop_duplicates(["team", "league"], keep="last").reset_index(drop=True)
        save_dataframe(merged_teams, "teams_stats")
        summary["teams"] = len(merged_teams)

    return summary
