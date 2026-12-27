import math
import re
import numpy as np
import pandas as pd


def _to_float(val, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float, np.number)):
        if math.isnan(float(val)) or math.isinf(float(val)):
            return default
        return float(val)
    s = str(val).strip().replace("%", "").replace("+", "")
    if not s or s.lower() in ("nan", "none", "null", "-", "—"):
        return default
    m = re.search(r"-?\d+(?:[.,]\d+)?", s)
    if not m:
        return default
    token = m.group(0)
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", token):
        token = token.replace(",", "")
    elif re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", token):
        token = token.replace(".", "")
    else:
        token = token.replace(",", ".")
    try:
        out = float(token)
        return default if (math.isnan(out) or math.isinf(out)) else out
    except Exception:
        return default


def _norm_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    if df is None or df.empty:
        return None
    norm_map = {_norm_key(c): c for c in df.columns}
    for cand in candidates:
        k = _norm_key(cand)
        if k in norm_map:
            return norm_map[k]
    return None


def _ensure_team_matchup_schema(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    team_col = _find_col(out, ("team", "squadra", "squad", "club"))
    if team_col and team_col != "team":
        out["team"] = out[team_col].astype(str).str.strip()
    elif "team" not in out.columns:
        out["team"] = ""

    if "league" not in out.columns:
        lg_col = _find_col(out, ("league", "campionato", "comp"))
        out["league"] = out[lg_col].astype(str).str.strip() if lg_col else "Campionato"

    numeric_cols = [
        "matches", "W", "D", "L", "Pts", "GD",
        "gf", "ga", "home_gf", "home_ga", "away_gf", "away_ga",
        "home_played", "away_played",
        "home_goals_for", "away_goals_for",
        "home_goals_against", "away_goals_against",
        "shots", "shots_conceded", "home_shots", "away_shots",
        "fouls_committed", "fouls_suffered", "home_fouls", "away_fouls",
        "yellow_cards", "home_yellow_cards", "away_yellow_cards",
        "sot", "raw_SoT%", "raw_SoT/90", "raw_G/SoT",
    ]
    for col in numeric_cols:
        found = col if col in out.columns else _find_col(out, (col,))
        if found:
            out[col] = out[found].apply(lambda v: _to_float(v, 0.0))

    if "matches" not in out.columns or (out["matches"] <= 0).all():
        if {"W", "D", "L"}.issubset(out.columns):
            out["matches"] = (out["W"] + out["D"] + out["L"]).clip(lower=0.0)
        elif {"home_played", "away_played"}.issubset(out.columns):
            out["matches"] = (out["home_played"] + out["away_played"]).clip(lower=0.0)
        else:
            out["matches"] = 1.0

    half_mp = (out["matches"] / 2.0).clip(lower=0.5)
    if "home_played" not in out.columns:
        out["home_played"] = half_mp
    if "away_played" not in out.columns:
        out["away_played"] = half_mp

    if "gf" not in out.columns:
        if {"home_gf", "away_gf"}.issubset(out.columns):
            out["gf"] = out["home_gf"] + out["away_gf"]
        elif {"home_goals_for", "away_goals_for"}.issubset(out.columns):
            out["gf"] = out["home_goals_for"] + out["away_goals_for"]
        else:
            out["gf"] = 0.0

    if "ga" not in out.columns:
        if {"home_ga", "away_ga"}.issubset(out.columns):
            out["ga"] = out["home_ga"] + out["away_ga"]
        elif {"home_goals_against", "away_goals_against"}.issubset(out.columns):
            out["ga"] = out["home_goals_against"] + out["away_goals_against"]
        else:
            out["ga"] = 0.0

    if "home_goals_for" not in out.columns:
        out["home_goals_for"] = out["home_gf"] if "home_gf" in out.columns else out["gf"] / 2.0
    if "away_goals_for" not in out.columns:
        out["away_goals_for"] = out["away_gf"] if "away_gf" in out.columns else out["gf"] / 2.0
    if "home_goals_against" not in out.columns:
        out["home_goals_against"] = out["home_ga"] if "home_ga" in out.columns else out["ga"] / 2.0
    if "away_goals_against" not in out.columns:
        out["away_goals_against"] = out["away_ga"] if "away_ga" in out.columns else out["ga"] / 2.0

    if "shots" not in out.columns:
        out["shots"] = (
            out["home_shots"] + out["away_shots"]
            if {"home_shots", "away_shots"}.issubset(out.columns)
            else 0.0
        )
    if "fouls_committed" not in out.columns:
        out["fouls_committed"] = (
            out["home_fouls"] + out["away_fouls"]
            if {"home_fouls", "away_fouls"}.issubset(out.columns)
            else 0.0
        )
    if "yellow_cards" not in out.columns:
        out["yellow_cards"] = (
            out["home_yellow_cards"] + out["away_yellow_cards"]
            if {"home_yellow_cards", "away_yellow_cards"}.issubset(out.columns)
            else 0.0
        )

    return out


def _poisson_pmf(k: int, lam: float) -> float:
    lam_c = max(0.05, min(float(lam), 10.0))
    return math.exp(-lam_c) * (lam_c ** k) / math.factorial(k)


def _match_team_row(df: pd.DataFrame, team_name: str) -> pd.Series:
    target = str(team_name).strip().lower()
    exact = df[df["team"].astype(str).str.strip().str.lower() == target]
    if not exact.empty:
        return exact.iloc[0]
    contains = df[df["team"].astype(str).str.lower().str.contains(re.escape(target), na=False)]
    if not contains.empty:
        return contains.iloc[0]
    return pd.Series(dtype=object)


def analyze_matchup(
    teams_df: pd.DataFrame,
    players_df: pd.DataFrame,
    league: str,
    home_team: str,
    away_team: str,
) -> dict:
    norm_teams = _ensure_team_matchup_schema(teams_df)
    if norm_teams.empty:
        return {
            "exp_home": 1.35,
            "exp_away": 1.05,
            "prob_1": 45.0,
            "prob_x": 27.0,
            "prob_2": 28.0,
            "over_25": 48.0,
            "btts": 50.0,
            "home": {"home_played": 0.0, "away_played": 0.0},
            "away": {"home_played": 0.0, "away_played": 0.0},
            "top_scorers": pd.DataFrame(),
        }

    lt = norm_teams[norm_teams["league"].astype(str).str.strip() == str(league).strip()].copy()
    if lt.empty:
        lt = norm_teams.copy()

    h_row = _match_team_row(lt, home_team)
    a_row = _match_team_row(lt, away_team)

    total_home_games = float(lt["home_played"].sum()) if "home_played" in lt.columns else 0.0
    total_away_games = float(lt["away_played"].sum()) if "away_played" in lt.columns else 0.0
    total_home_games = total_home_games if total_home_games > 0 else float(lt["matches"].sum() or 1.0)
    total_away_games = total_away_games if total_away_games > 0 else float(lt["matches"].sum() or 1.0)

    avg_home_gf = float(lt["home_goals_for"].sum()) / total_home_games if total_home_games else 1.35
    avg_away_gf = float(lt["away_goals_for"].sum()) / total_away_games if total_away_games else 1.05
    avg_home_gf = avg_home_gf if avg_home_gf > 0 else 1.35
    avg_away_gf = avg_away_gf if avg_away_gf > 0 else 1.05

    h_mp = max(_to_float(h_row.get("matches"), 0.0), _to_float(h_row.get("home_played"), 0.0) * 2.0, 1.0)
    a_mp = max(_to_float(a_row.get("matches"), 0.0), _to_float(a_row.get("away_played"), 0.0) * 2.0, 1.0)

    h_gf_pg = (_to_float(h_row.get("home_goals_for"), 0.0) / max(_to_float(h_row.get("home_played"), h_mp / 2.0), 0.5))
    if h_gf_pg <= 0:
        h_gf_pg = _to_float(h_row.get("gf"), 0.0) / h_mp

    h_ga_pg = (_to_float(h_row.get("home_goals_against"), 0.0) / max(_to_float(h_row.get("home_played"), h_mp / 2.0), 0.5))
    if h_ga_pg <= 0:
        h_ga_pg = _to_float(h_row.get("ga"), 0.0) / h_mp

    a_gf_pg = (_to_float(a_row.get("away_goals_for"), 0.0) / max(_to_float(a_row.get("away_played"), a_mp / 2.0), 0.5))
    if a_gf_pg <= 0:
        a_gf_pg = _to_float(a_row.get("gf"), 0.0) / a_mp

    a_ga_pg = (_to_float(a_row.get("away_goals_against"), 0.0) / max(_to_float(a_row.get("away_played"), a_mp / 2.0), 0.5))
    if a_ga_pg <= 0:
        a_ga_pg = _to_float(a_row.get("ga"), 0.0) / a_mp

    h_att = max(0.35, min(2.4, h_gf_pg / avg_home_gf)) if h_gf_pg > 0 else 1.0
    a_def = max(0.35, min(2.4, a_ga_pg / avg_home_gf)) if a_ga_pg > 0 else 1.0
    a_att = max(0.35, min(2.4, a_gf_pg / avg_away_gf)) if a_gf_pg > 0 else 1.0
    h_def = max(0.35, min(2.4, h_ga_pg / avg_away_gf)) if h_ga_pg > 0 else 1.0

    exp_home = round(max(0.25, min(4.2, avg_home_gf * h_att * a_def)), 2)
    exp_away = round(max(0.20, min(3.8, avg_away_gf * a_att * h_def)), 2)

    p1 = px = p2 = over25 = btts = 0.0
    for i in range(7):
        pi = _poisson_pmf(i, exp_home)
        for j in range(7):
            pr = pi * _poisson_pmf(j, exp_away)
            if i > j:
                p1 += pr
            elif i == j:
                px += pr
            else:
                p2 += pr
            if i + j >= 3:
                over25 += pr
            if i >= 1 and j >= 1:
                btts += pr
    tot = max(p1 + px + p2, 1e-9)

    top_scorers = pd.DataFrame()
    if players_df is not None and not players_df.empty:
        p_work = players_df.copy()
        if "league" in p_work.columns:
            sub = p_work[p_work["league"].astype(str).str.strip() == str(league).strip()]
            if not sub.empty:
                p_work = sub
        t_col = _find_col(p_work, ("squadra", "team", "squad", "club"))
        if t_col:
            mask = p_work[t_col].astype(str).str.lower().apply(
                lambda x: str(home_team).lower() in x or str(away_team).lower() in x
            )
            if mask.any():
                p_work = p_work[mask]
        g_col = _find_col(p_work, ("gls", "goals", "gol", "gf"))
        if g_col:
            p_work["_gls"] = p_work[g_col].apply(lambda v: _to_float(v, 0.0))
            top_scorers = p_work.sort_values("_gls", ascending=False).drop(columns=["_gls"]).head(10)

    return {
        "exp_home": exp_home,
        "exp_away": exp_away,
        "prob_1": round((p1 / tot) * 100, 1),
        "prob_x": round((px / tot) * 100, 1),
        "prob_2": round((p2 / tot) * 100, 1),
        "over_25": round(over25 * 100, 1),
        "btts": round(btts * 100, 1),
        "home": {
            "team": home_team,
            "home_played": _to_float(h_row.get("home_played"), h_mp / 2.0),
            "away_played": _to_float(h_row.get("away_played"), h_mp / 2.0),
        },
        "away": {
            "team": away_team,
            "home_played": _to_float(a_row.get("home_played"), a_mp / 2.0),
            "away_played": _to_float(a_row.get("away_played"), a_mp / 2.0),
        },
        "top_scorers": top_scorers,
    }


def normalize_teams_csv(df: pd.DataFrame) -> pd.DataFrame:
    return _ensure_team_matchup_schema(df)


def normalize_players_csv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    p_col = _find_col(out, ("giocatore", "player", "name"))
    t_col = _find_col(out, ("squadra", "team", "squad", "club"))
    if p_col and p_col != "Giocatore":
        out["Giocatore"] = out[p_col].astype(str).str.strip()
    if t_col and t_col != "Squadra":
        out["Squadra"] = out[t_col].astype(str).str.strip()
    return out.reset_index(drop=True)


def filter_match_csv_players(df: pd.DataFrame, home_team: str, away_team: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    t_col = _find_col(df, ("squadra", "team", "squad", "club"))
    if not t_col:
        return df.copy()
    h_low = str(home_team).strip().lower()
    a_low = str(away_team).strip().lower()
    mask = df[t_col].astype(str).str.lower().apply(lambda x: (h_low in x) or (a_low in x))
    return df[mask].reset_index(drop=True)
