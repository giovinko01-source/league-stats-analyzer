import re
import pandas as pd

ALIAS_MAP = {
    "mp": ["mp", "tempo di riproduzione__mp"],
    "min": ["min", "tempo di riproduzione__min"],
    "90s": ["anni '90", "anni90", "tempo di riproduzione__anni90", "90s"],
    "gls": ["prestazioni__gls", "standard__gls", "gls"],
    "ast": ["prestazioni__ast", "ast"],
    "pk": ["prestazioni__pk", "standard__pk", "pk"],
    "pkatt": ["prestazioni__pkatt", "standard__pkatt", "pkatt"],
    "crdy": ["prestazioni__crdy", "crdy"],
    "crdr": ["prestazioni__crdr", "crdr"],
    "2crdy": ["prestazioni__2crdy", "2crdy"],
    "fls": ["prestazioni__fls", "fls"],
    "fld": ["prestazioni__fld", "fld"],
    "crs": ["prestazioni__crs", "crs"],
    "int": ["prestazioni__int", "int"],
    "tklw": ["prestazioni__tklw", "tklw"],
    "pkwon": ["prestazioni__pkwon", "pkwon"],
    "pkcon": ["prestazioni__pkcon", "pkcon"],
    "og": ["prestazioni__og", "og"],
    "sh": ["standard__sh", "sh"],
    "sot": ["standard__sot", "sot"],
    "sot_pct": ["standard__sot%", "sot%"],
    "sh_90": ["standard__sh/90", "sh/90"],
    "sot_90": ["standard__sot/90", "sot/90"],
    "g_sh": ["standard__g/sh", "g/sh"],
    "g_sot": ["standard__g/sot", "g/sot"],
}

TEAM_NAME_FIXES = {
    "milano": "Milan",
    "come": "Como",
}


def normalize_fbref_team_name(raw_name: str, strip_vs: bool = False) -> str:
    s = str(raw_name or "").strip()
    if strip_vs:
        s = re.sub(r"^vs\s+", "", s, flags=re.I).strip()
    low = s.lower()
    return TEAM_NAME_FIXES.get(low, s)


def flatten_fbref_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        cols = []
        for grp, sub in out.columns:
            g = "" if "unnamed" in str(grp).lower() else str(grp).strip()
            s = re.sub(r"[^\w/%+-]+", "", str(sub).strip())
            cols.append(f"{g}__{s}" if g else s)
        out.columns = cols
    else:
        out.columns = [re.sub(r"[^\w/%+-]+", "", str(c).strip()) for c in out.columns]
    return out.loc[:, ~out.columns.duplicated(keep="first")].copy()


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    low_map = {str(c).lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in low_map:
            return low_map[cand.lower()]
    for c in df.columns:
        low = str(c).lower()
        if any(cand.lower() in low for cand in candidates):
            return c
    return None


def merge_fbref_team_exports(
    frames: list[pd.DataFrame],
    league: str,
    is_opponent: bool = False,
) -> pd.DataFrame:
    normalized = []
    for raw in frames:
        if raw is None or raw.empty:
            continue
        flat = flatten_fbref_columns(raw)
        team_col = _pick_col(flat, ["squadra", "team", "squad"])
        if not team_col:
            continue

        part = pd.DataFrame()
        part["team"] = flat[team_col].apply(lambda v: normalize_fbref_team_name(v, strip_vs=is_opponent))
        part["league"] = league
        part["scope"] = "opponent" if is_opponent else "own"

        for target, cands in ALIAS_MAP.items():
            src = _pick_col(flat, cands)
            if src:
                part[target] = pd.to_numeric(flat[src], errors="coerce")

        normalized.append(part)

    if not normalized:
        return pd.DataFrame()

    combined = pd.concat(normalized, ignore_index=True)
    metric_cols = [c for c in ALIAS_MAP.keys() if c in combined.columns]
    merged = combined.groupby(["league", "scope", "team"], as_index=False)[metric_cols].first()

    rename_compat = {
        "mp": "matches",
        "gls": "gf",
        "ast": "assists",
        "sh": "shots",
        "fls": "fouls_committed",
        "fld": "fouls_suffered",
        "crs": "corners",
        "crdy": "yellow_cards",
        "crdr": "red_cards",
        "sot_pct": "raw_SoT%",
        "sot_90": "raw_SoT/90",
        "g_sh": "raw_G/Sh",
        "g_sot": "raw_G/SoT",
    }
    for src, dst in rename_compat.items():
        if src in merged.columns and dst not in merged.columns:
            merged[dst] = merged[src]
    return merged
