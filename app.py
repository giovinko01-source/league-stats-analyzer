import io, math, re, unicodedata
import pandas as pd
import streamlit as st
from backend.database import load_dataframe, save_dataframe, vacuum_database
from backend.fetcher import update_all_data
from backend.analyzer import analyze_matchup, normalize_players_csv

try:
    from backend.importers import merge_fbref_team_exports, normalize_fbref_team_name
except Exception:
    merge_fbref_team_exports = None
    def normalize_fbref_team_name(raw_name: str, strip_vs: bool = False) -> str:
        s = re.sub(r"^vs\s+", "", str(raw_name or "").strip(), flags=re.I).strip() if strip_vs else str(raw_name or "").strip()
        return {"milano": "Milan", "come": "Como"}.get(s.lower(), s)

st.set_page_config(page_title="Leagues Stats Analyzer", layout="wide")
st.title("⚽ Campionati Europei & UCL — Analisi & Incrocio Match")

st.markdown("""
<style>
[data-testid="stMetricDelta"] svg { display: none; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; font-size: 1.5rem; }
.match-banner {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 10px; padding: 14px 18px; border-radius: 12px;
    background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.12);
    margin: 8px 0 14px 0;
}
.sec-lbl {
    font-size: 0.78rem; font-weight: 700; letter-spacing: 0.06em;
    text-transform: uppercase; opacity: 0.78; margin: 16px 0 8px 0;
}
.bar-1x2 {
    display: flex; height: 32px; border-radius: 9px; overflow: hidden;
    font-weight: 700; font-size: 0.85rem; color: #fff; margin: 6px 0 14px 0;
}
.bar-1x2 > div { display: flex; align-items: center; justify-content: center; white-space: nowrap; }
.score-grid {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px;
    margin: 4px 0 14px 0;
}
@media (max-width: 900px) {
    .score-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.score-card {
    padding: 10px 12px; border-radius: 10px; text-align: center;
    background: rgba(255,255,255,0.035); border: 1px solid rgba(255,255,255,0.10);
}
.score-rank { font-size: 0.72rem; opacity: 0.65; }
.score-val { font-size: 1.15rem; font-weight: 800; margin: 2px 0; font-variant-numeric: tabular-nums; }
.score-prob { font-size: 0.85rem; color: #90caf9; font-weight: 600; font-variant-numeric: tabular-nums; }
.cmp-table {
    width: 100%; border-collapse: collapse; margin: 6px 0 14px 0;
    font-variant-numeric: tabular-nums;
}
.cmp-table th {
    font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em;
    opacity: 0.7; padding: 8px 10px; border-bottom: 1px solid rgba(255,255,255,0.12);
    text-align: left;
}
.cmp-table td {
    padding: 9px 10px; border-bottom: 1px solid rgba(255,255,255,0.06);
    vertical-align: middle; font-size: 0.92rem;
}
.num-c { text-align: center; font-weight: 700; white-space: nowrap; }
.num-tot { text-align: right; opacity: 0.8; white-space: nowrap; }
</style>
""", unsafe_allow_html=True)

CORE_LEAGUES = ["Serie A", "Premier League", "La Liga", "Bundesliga", "Ligue 1", "Eredivisie", "Champions League"]
UPCOMING_ST = {"NS", "TBD", "SCHEDULED", "TIMED", "NOT STARTED"}
FINISHED_ST = {"FT", "AET", "PEN", "FINISHED", "PST", "CANC", "ABD", "AWD", "WO", "LIVE", "1H", "2H", "HT", "ET", "P"}
DIV_MAP = {"I1": "Serie A", "E0": "Premier League", "SP1": "La Liga", "D1": "Bundesliga", "F1": "Ligue 1", "N1": "Eredivisie"}
NOISE_LEAGUE_RE = re.compile(
    r"\b(squad|falli|fouls|stats|vs|avversari|giocatori|players|arbitri|referees)\b",
    flags=re.I,
)
TEAM_COLS = ["team", "matches", "W", "D", "L", "Pts", "GD", "gf", "ga", "shots", "shots_conceded", "fouls_committed", "fouls_suffered", "yellow_cards", "corners", "corners_conceded", "raw_SoT%", "raw_SoT/90", "raw_G/SoT"]
VS_COLS = ["team", "matches", "gf", "ga", "shots", "shots_conceded", "fouls_committed", "fouls_suffered", "yellow_cards", "corners", "corners_conceded"]

REF_KEYS = {
    "name": ("referee", "arbitro", "name"),
    "mp": ("matches", "partite", "partite_in_archivio", "mp", "games"),
    "yc": ("yc_per_match", "gialli_media", "gialli_partita", "yc_pg", "crdy_pg"),
    "rc": ("rc_per_match", "rossi_media", "rossi_partita", "rc_pg", "crdr_pg"),
    "fls": ("fouls_per_match", "falli_media", "falli_partita", "fls_pg"),
    "pen": ("pen_per_match", "rigori_media", "rigori_partita", "pen_pg"),
}

CL_PREFIX_RE = re.compile(
    r"^(?:a|it|esso|essere|di|es|fr|pt|az|cz|sk|tr|ua|gr|no)\s+",
    flags=re.I,
)

CLUB_GROUPS = {
    # Serie A
    "inter": {"inter", "inter milan", "internazionale", "fc internazionale milano", "fc inter milano", "internazionale milano"},
    "milan": {"milan", "ac milan", "milano"},
    "como": {"como", "come", "como 1907"},
    "genoa": {"genoa", "genova", "genoa cfc"},
    "napoli": {"napoli", "ssc napoli"},
    "roma": {"roma", "as roma"},
    "verona": {"verona", "hellas verona"},
    # Premier League
    "man_city": {"manchester city", "man city", "manchester city fc"},
    "man_utd": {"manchester united", "man utd", "manchester utd", "manchester united fc"},
    "newcastle": {"newcastle", "newcastle united", "newcastle united fc"},
    "tottenham": {"tottenham", "tottenham hotspur", "spurs"},
    "wolves": {"wolves", "wolverhampton", "wolverhampton wanderers"},
    "brighton": {"brighton", "brighton and hove albion", "brighton & hove albion"},
    "west_ham": {"west ham", "west ham united"},
    "nottingham": {"nottingham", "nottingham forest", "nott m forest", "nott'm forest", "nottingham forest fc"},
    "coventry": {"coventry", "coventry city"},
    "hull": {"hull", "hull city"},
    "leeds": {"leeds", "leeds united"},
    # La Liga
    "atletico": {"atletico madrid", "atlético madrid", "ath madrid", "atletico"},
    "athletic": {"athletic bilbao", "athletic club", "ath bilbao", "bilbao"},
    "real_sociedad": {"real sociedad", "sociedad"},
    "deportivo": {"dep a coruna", "deportivo la coruna", "la coruna", "coruna"},
    "espanyol": {
        "espanyol", "espanol", "rcd espanyol",
        "rcd espanyol de barcelona", "espanyol de barcelona",
    },
    "betis": {"betis", "real betis", "real betis balompie"},
    "rayo_vallecano": {"rayo vallecano", "vallecano", "rayo"},
    "racing_santander": {"racing sant", "racing santander", "santander", "real racing club"},
    "barcelona": {"barcelona", "barcellona", "fc barcelona"},
    # Bundesliga
    "leverkusen": {"leverkusen", "bayer leverkusen"},
    "bayern": {"bayern", "bayern munich", "bayern munchen", "fc bayern munchen", "bayern monaco"},
    "dortmund": {"dortmund", "borussia dortmund", "bvb"},
    "augsburg": {"augsburg", "fc augsburg", "augusta"},
    "rb_leipzig": {"rb leipzig", "leipzig", "rasenballsport leipzig", "rb lipsia", "lipsia"},
    "stuttgart": {"stuttgart", "vfb stuttgart", "stoccarda"},
    "werder_bremen": {"werder bremen", "bremen", "sv werder bremen", "werder brema"},
    "schalke": {"schalke", "schalke 04", "fc schalke 04"},
    "union_berlin": {"union berlin", "1 fc union berlin"},
    "paderborn": {"paderborn", "paderborn 07", "sc paderborn", "sc paderborn 07"},
    "freiburg": {"freiburg", "friburgo", "sc freiburg"},
    "hamburg": {"hamburg", "hamburger sv"},
    "frankfurt": {"frankfurt", "ein frankfurt", "eintracht frankfurt", "francoforte"},
    "monchengladbach": {"monchengladbach", "m gladbach", "m'gladbach", "borussia monchengladbach"},
    "koln": {"koln", "fc koln", "1 fc koln", "1. fc koln", "1. fc köln", "colonia", "cologne"},
    # Ligue 1 / UCL
    "psg": {"psg", "paris saint germain", "paris saint-germain", "parigi sg"},
    "lyon": {"lyon", "olympique lyonnais", "lione"},
    "marseille": {"marseille", "olympique de marseille", "marsiglia"},
    "lens": {"lens", "lente", "rc lens"},
    "porto": {"porto", "fc porto"},
    "sporting_cp": {"sporting cp", "sporting lisbon"},
    "club_brugge": {"club brugge", "brugge"},
    # Eredivisie
    "psv": {"psv", "psv eindhoven"},
    "ajax": {"ajax", "ajax amsterdam"},
    "feyenoord": {"feyenoord", "feyenoord rotterdam"},
    "den_haag": {"den haag", "ado den haag"},
    "fortuna_sittard": {"fortuna sittard", "for sittard"},
    "nijmegen": {"nijmegen", "nec nijmegen"},
    "sparta_rotterdam": {"sparta rotterdam", "sparta r", "sparta r."},
}

CANONICAL_LABELS = {
    "genoa": "Genoa",
    "coventry": "Coventry City",
    "hull": "Hull City",
    "leeds": "Leeds United",
    "nottingham": "Nottingham Forest",
    "athletic": "Athletic Club",
    "atletico": "Atletico Madrid",
    "deportivo": "Deportivo La Coruna",
    "espanyol": "Espanyol",
    "betis": "Real Betis",
    "rayo_vallecano": "Rayo Vallecano",
    "racing_santander": "Racing Santander",
    "paderborn": "SC Paderborn 07",
    "freiburg": "SC Freiburg",
    "hamburg": "Hamburger SV",
    "frankfurt": "Eintracht Frankfurt",
    "monchengladbach": "Monchengladbach",
    "koln": "1. FC Köln",
    "augsburg": "FC Augsburg",
    "rb_leipzig": "RB Leipzig",
    "stuttgart": "VfB Stuttgart",
    "werder_bremen": "Werder Bremen",
    "schalke": "Schalke 04",
    "union_berlin": "Union Berlin",
    "bayern": "Bayern Munich",
    "leverkusen": "Bayer Leverkusen",
    "inter": "Inter",
    "milan": "AC Milan",
    "man_city": "Manchester City",
    "man_utd": "Manchester United",
    "lens": "Lens",
    "psg": "PSG",
    "porto": "Porto",
    "sporting_cp": "Sporting CP",
}

st.session_state.setdefault("db_tick", 0)
def bump_db():
    st.cache_data.clear()
    st.session_state["db_tick"] += 1

@st.cache_data(show_spinner=False)
def load_tbl(name: str, _tick: int = 0) -> pd.DataFrame:
    try:
        df = load_dataframe(name)
    except ValueError:
        return pd.DataFrame()
    return df.loc[:, ~df.columns.duplicated(keep="last")].reset_index(drop=True) if not df.empty else pd.DataFrame()

def safe_save(df: pd.DataFrame, name: str):
    try:
        save_dataframe(df, name)
    except ValueError:
        pass

def normalize_league_name(name: str, fallback: str = "Altro") -> str:
    s = re.sub(r"\s+", " ", str(name or "").strip())
    if not s or s.lower() in ("none", "nan", "null", "importato"):
        return fallback
    low = re.sub(r"[_\-]+", " ", s.lower()).strip()
    if low.upper() in DIV_MAP:
        return DIV_MAP[low.upper()]
    rules = (
        (("champions", "ucl", "uefa champions"), "Champions League"),
        (("serie a", "seri a", "seriea", "lega serie a"), "Serie A"),
        (("premier league", "premier", "epl"), "Premier League"),
        (("bundesliga", "bundes"), "Bundesliga"),
        (("la liga", "laliga", "primera division", "liga"), "La Liga"),
        (("ligue 1", "ligue1", "ligue"), "Ligue 1"),
        (("eredivisie", "erdivise", "ered"), "Eredivisie"),
    )
    for keys, target in rules:
        if any(k in low for k in keys):
            return target
    return s

def norm_league(df: pd.DataFrame, fallback: str = "Altro") -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    out = df.loc[:, ~df.columns.duplicated(keep="last")].copy()
    if "league" not in out.columns:
        out["league"] = fallback
    out["league"] = out["league"].fillna("").astype(str).str.strip().apply(lambda x: normalize_league_name(x, fallback))
    return out.reset_index(drop=True)

def upsert_league(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    n = norm_league(new)
    if n.empty:
        return norm_league(old)
    if old.empty:
        return n
    o = norm_league(old)
    rep = set(n["league"].unique())
    keep_mask = ~o["league"].isin(rep)
    return pd.concat([o[keep_mask], n], ignore_index=True).reset_index(drop=True)

def strip_acc(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(s or "")) if not unicodedata.combining(c))

def norm_search(txt: str) -> str:
    return re.sub(r"\s+", " ", strip_acc(txt).lower()).strip()

def clean_team_raw_name(raw: str, league: str = "") -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    lg = normalize_league_name(league, "")
    if lg != "Ligue 1" and (lg == "Champions League" or CL_PREFIX_RE.match(s)):
        s = CL_PREFIX_RE.sub("", s).strip()
    return normalize_fbref_team_name(s, strip_vs=True).strip()

def club_id(raw: str, league: str = "") -> str:
    cleaned = clean_team_raw_name(raw, league)
    s = strip_acc(cleaned.lower()).strip()
    s = re.sub(r"^(eng|es|de|fr|it|pt|nl|be|tr|gr|sk|hr|at|ch|dk|se|no|pl|cz|ro|bg|rs|ua|ru)\s+", "", s)
    s = re.sub(r"^\d+\.?\s+", "", s)
    s_clean = re.sub(r"\b(fc|cf|sc|ac|as|ss|us|rc|cd|sd|ud|sv|ssc|afc|bfc|calcio|sporting)\b", " ", s)
    s_clean = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\s&]", " ", s_clean)).strip()

    if normalize_league_name(league, "") != "Ligue 1":
        if "internazionale" in s or re.fullmatch(r"(fc\s+)?inter(\s+milan|\s+milano)?", s_clean):
            return "inter"
        if re.fullmatch(r"(ac\s+)?milan(o)?", s_clean):
            return "milan"
        if "city" in s_clean and ("man" in s_clean or "manchester" in s_clean):
            return "man_city"
        if ("united" in s_clean or "utd" in s_clean) and ("man" in s_clean or "manchester" in s_clean):
            return "man_utd"

        for cid, variants in CLUB_GROUPS.items():
            norm_vars = {strip_acc(v.lower()).strip() for v in variants}
            if s in norm_vars or s_clean in norm_vars:
                return cid

    toks = set(s_clean.split())
    return " ".join(sorted(toks)) if toks else ""

def canonical_team_display(raw: str, league: str = "") -> str:
    cleaned = clean_team_raw_name(raw, league)
    if normalize_league_name(league, "") == "Ligue 1":
        return cleaned
    cid = club_id(cleaned, league)
    if cid in CANONICAL_LABELS:
        return CANONICAL_LABELS[cid]
    return cleaned

def teams_match(a: str, b: str, league: str = "") -> bool:
    if normalize_league_name(league, "") == "Ligue 1":
        return norm_search(a) == norm_search(b)
    ca, cb = club_id(a, league), club_id(b, league)
    return bool(ca and cb and ca == cb)

def find_team_index(options: list[str], target: str, league: str = "") -> int:
    if not options:
        return 0
    if target in options:
        return options.index(target)

    for i, opt in enumerate(options):
        if teams_match(opt, target, league):
            return i

    stop_toks = {
        "fc", "cf", "rcd", "real", "club", "de", "del", "la", "las", "los",
        "balompie", "barcelona", "madrid",
    }
    t_norm = re.sub(r"^\d+\.?\s+", "", norm_search(target))
    t_toks = {t for t in t_norm.split() if len(t) > 2 and t not in stop_toks}

    best_i, best_score = -1, 0.0
    for i, opt in enumerate(options):
        o_norm = norm_search(opt)
        o_toks = {t for t in o_norm.split() if len(t) > 2 and t not in stop_toks}
        if t_toks and o_toks:
            inter = len(t_toks & o_toks)
            if inter:
                score = inter / min(len(t_toks), len(o_toks))
                if score > best_score:
                    best_score, best_i = score, i

    return best_i if best_i != -1 and best_score >= 0.6 else 0

def unique_league_teams(df: pd.DataFrame, league: str) -> list[str]:
    if df.empty or "team" not in df.columns:
        return []
    target_lg = normalize_league_name(league)
    sub = df[df["league"].apply(lambda x: normalize_league_name(x) == target_lg)]
    if target_lg == "Ligue 1":
        return sorted({str(t).strip() for t in sub["team"].dropna() if str(t).strip()})
    by_id: dict[str, str] = {}
    for raw_t in sub["team"].dropna().astype(str):
        t = raw_t.strip()
        if not t:
            continue
        key = club_id(t, target_lg) or norm_search(t)
        cand = canonical_team_display(t, target_lg)
        if key not in by_id:
            by_id[key] = cand
        elif len(cand) > len(by_id[key]) and not cand.lower().startswith("augusta"):
            by_id[key] = cand
    return sorted(set(by_id.values()))

def to_float(v, default: float = 0.0) -> float:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return default
    s = re.sub(r"[^\d,.\-]", "", str(v).replace("\u00a0", "").strip())
    if not s or s in ("-", ".", ","):
        return default
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
        s = s.replace(",", "")
    elif re.fullmatch(r"-?\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except Exception:
        return default

def is_missing_val(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    s = str(v).strip().lower()
    return s in ("", "none", "nan", "null", "-")

def clean_num(s: pd.Series) -> pd.Series:
    return s.apply(lambda x: to_float(x, 0.0)).astype(float)

def poisson_pmf(k: int, lam: float) -> float:
    lam_c = max(0.01, min(lam, 12.0))
    return math.exp(-lam_c) * (lam_c ** k) / math.factorial(k)

def bayes_rate(rate: float, n90: float, prior: float, w: float = 6.0) -> float:
    n = max(0.0, float(n90))
    return (n * rate + w * prior) / (n + w)

def strip_headers(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.dropna(how="all").copy()
    low = {str(c).strip().lower(): c for c in work.columns}
    name_c = next((low[k] for k in ("giocatore", "player", "name", "squadra", "team") if k in low), None)
    mask = []
    for _, r in work.iterrows():
        v0 = str(r.iloc[0]).strip().lower()
        nv = str(r.get(name_c, "")).strip().lower() if name_c else v0
        mask.append(nv not in ("", "giocatore", "player", "squadra", "team", "nan", "none") and v0 not in ("rk", "rank", "#"))
    return work[mask].loc[:, ~work.columns.duplicated()].reset_index(drop=True)

def read_upload(name: str, raw: bytes) -> pd.DataFrame:
    low = name.lower()
    if low.endswith((".xlsx", ".xls")):
        for eng in (["openpyxl", "xlrd"] if low.endswith(".xlsx") else ["xlrd", "openpyxl"]):
            try:
                df = pd.read_excel(io.BytesIO(raw), engine=eng).dropna(how="all")
                if len(df) > 1 and any(k in " ".join(str(x) for x in df.iloc[0].fillna("")).lower() for k in ("prestazioni", "unnamed")):
                    df.columns = [str(x).strip() or f"col_{i}" for i, x in enumerate(df.iloc[1].fillna(""))]
                    df = df.iloc[2:]
                out = strip_headers(df)
                if not out.empty and out.shape[1] > 1:
                    return out
            except Exception:
                pass
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            txt = raw.decode(enc)
        except Exception:
            continue
        if "<table" in txt.lower() or "<html" in txt.lower():
            try:
                dfs = pd.read_html(io.StringIO(txt))
                t = max(dfs, key=lambda d: d.shape[0] * d.shape[1]).copy()
                if isinstance(t.columns, pd.MultiIndex):
                    t.columns = [str(c[-1]).strip() or str(c[0]).strip() for c in t.columns]
                t.columns = [str(c).strip() or f"col_{i}" for i, c in enumerate(t.columns)]
                return strip_headers(t)
            except Exception:
                pass
        lines = [l for l in txt.splitlines() if l.strip()]
        for sep in (",", ";", "\t"):
            try:
                cand = lines[1:] if len(lines) > 2 and lines[0].count(sep) < lines[1].count(sep) // 2 else lines
                df = pd.read_csv(io.StringIO("\n".join(cand)), sep=sep)
                if df.shape[1] > 1:
                    return strip_headers(df)
            except Exception:
                pass
    raise ValueError(f"Impossibile leggere '{name}'.")

def detect_league(fname: str, sel: str, df: pd.DataFrame) -> str:
    if sel and sel != "Auto / Dal file":
        return normalize_league_name(sel)
    low = {str(c).strip().lower(): c for c in df.columns}
    for k in ("league", "campionato", "comp"):
        if k in low:
            vals = df[low[k]].dropna().astype(str).str.strip()
            if not vals.empty and vals.iloc[0]:
                return normalize_league_name(vals.iloc[0])
    fn = fname.lower()
    for pat, lg in (("champ", "Champions League"), ("ucl", "Champions League"), ("eredivisie", "Eredivisie"),
                    ("erdivise", "Eredivisie"), ("serie", "Serie A"), ("premier", "Premier League"),
                    ("liga", "La Liga"), ("bundes", "Bundesliga"), ("ligue", "Ligue 1")):
        if pat in fn:
            return lg
    if "div" in low:
        d = str(df[low["div"]].dropna().iloc[0]).strip() if not df[low["div"]].dropna().empty else ""
        if d in DIV_MAP:
            return DIV_MAP[d]
    return re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", fname.rsplit(".", 1)[0])).strip().title() or "Importato"

def is_fd_csv(df: pd.DataFrame) -> bool:
    cols = {str(c).strip() for c in df.columns}
    return {"HomeTeam", "AwayTeam"}.issubset(cols) and ({"FTHG", "FTAG"}.issubset(cols) or {"AvgH", "AvgA"}.issubset(cols))

def transform_fd(raw: pd.DataFrame, league: str):
    w = raw.copy()
    low = {str(c).strip().lower(): c for c in w.columns}
    league = normalize_league_name(league)
    w["league"] = league
    dt = pd.to_datetime(w[low["date"]], errors="coerce") if "date" in low else pd.NaT
    w["date"] = dt.dt.strftime("%Y-%m-%d") if hasattr(dt, "dt") else ""
    fix_cols = [c for c in ["league", "date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HxG", "AxG", "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR", "AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"] if c in w.columns]
    fix = w[fix_cols].rename(columns={"HomeTeam": "home_team", "AwayTeam": "away_team"}).copy()
    fix["status"] = "FT"
    hc, ac = low.get("hometeam"), low.get("awayteam")
    if not hc or not ac:
        return fix, pd.DataFrame()
    def num(k): return clean_num(w[low[k]]) if k in low else pd.Series(0.0, index=w.index)
    fthg, ftag, hxg, axg, hs, as_, hst, ast, hf, af, hc_, ac_, hy, ay = map(num, ("fthg","ftag","hxg","axg","hs","as","hst","ast","hf","af","hc","ac","hy","ay"))
    ftr = w[low["ftr"]].astype(str).str.strip().str.upper() if "ftr" in low else pd.Series("", index=w.index)
    teams = sorted((set(w[hc].dropna().astype(str).str.strip()) | set(w[ac].dropna().astype(str).str.strip())) - {"", "nan"})
    rows = []
    for t in teams:
        hm, am = w[hc].astype(str).str.strip() == t, w[ac].astype(str).str.strip() == t
        mp = int(hm.sum() + am.sum())
        if not mp: continue
        w_cnt = int((hm & (ftr == "H")).sum() + (am & (ftr == "A")).sum())
        d_cnt = int((hm & (ftr == "D")).sum() + (am & (ftr == "D")).sum())
        l_cnt = mp - w_cnt - d_cnt
        gf = float(fthg[hm].sum() + ftag[am].sum())
        ga = float(ftag[hm].sum() + fthg[am].sum())
        sh = float(hs[hm].sum() + as_[am].sum())
        sot = float(hst[hm].sum() + ast[am].sum())
        rows.append({
            "team": canonical_team_display(t, league), "league": league, "matches": mp, "W": w_cnt, "D": d_cnt, "L": l_cnt, "Pts": w_cnt * 3 + d_cnt,
            "gf": gf, "ga": ga, "GD": gf - ga, "xg": float(hxg[hm].sum() + axg[am].sum()), "xga": float(axg[hm].sum() + hxg[am].sum()),
            "shots": sh, "shots_conceded": float(as_[hm].sum() + hs[am].sum()), "sot": sot,
            "fouls_committed": float(hf[hm].sum() + af[am].sum()), "fouls_suffered": float(af[hm].sum() + hf[am].sum()),
            "corners": float(hc_[hm].sum() + ac_[am].sum()), "corners_conceded": float(ac_[hm].sum() + hc_[am].sum()),
            "yellow_cards": float(hy[hm].sum() + ay[am].sum()),
            "raw_SoT%": round(sot / sh * 100, 1) if sh else 0.0, "raw_SoT/90": round(sot / mp, 2),
            "raw_G/SoT": round(gf / sot * 100, 1) if sot else 0.0,
        })
    return fix, pd.DataFrame(rows).sort_values(["Pts", "GD", "gf"], ascending=False).reset_index(drop=True)

def norm_teams_tbl(df: pd.DataFrame, league: str, is_opp: bool = False) -> pd.DataFrame:
    df = strip_headers(df)
    low = {str(c).strip().lower(): c for c in df.columns}
    tc = next((low[k] for k in ("squadra", "team", "squad", "club", "home_team") if k in low), None)
    if not tc:
        return pd.DataFrame()
    lg = normalize_league_name(league)
    out = pd.DataFrame({
        "team": df[tc].apply(lambda v: canonical_team_display(normalize_fbref_team_name(v, strip_vs=is_opp), lg)),
        "league": lg,
    })
    mapping = {
        "matches": ("mp", "pg", "partite", "matches"), "W": ("w", "v"), "D": ("d", "p"), "L": ("l", "s"),
        "Pts": ("pts", "pt"), "GD": ("gd", "dr"), "gf": ("gls", "gf", "gol fatti"), "ga": ("gs", "ga", "gol subiti"),
        "xg": ("xg",), "xga": ("xga",), "shots": ("sh", "tiri", "shots"), "shots_conceded": ("shots_conceded", "tiri_subiti"),
        "sot": ("sot", "tiri in porta"), "fouls_committed": ("fls", "falli commessi"), "fouls_suffered": ("fld", "falli subiti"),
        "corners": ("corners", "ck", "corner"), "corners_conceded": ("corners_conceded", "ck_conceded"),
        "yellow_cards": ("crdy", "gialli", "yc"), "assists": ("ast", "assists"),
    }
    for dst, cands in mapping.items():
        f = next((low[c] for c in cands if c in low), None)
        out[dst] = clean_num(df[f]) if f else 0.0
    for c in df.columns:
        sc = f"raw_{str(c).strip()}"
        if sc not in out.columns:
            out[sc] = df[c]
    if merge_fbref_team_exports:
        try:
            fb = merge_fbref_team_exports([df], league=lg, is_opponent=is_opp)
            for c in fb.columns:
                if c not in ("league", "scope", "team") and c not in out.columns:
                    out[c] = fb[c].values
        except Exception:
            pass
    return out[out["team"] != ""].reset_index(drop=True)

def dedupe_teams_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "team" not in df.columns:
        return df
    w = norm_league(df)
    w["_lg"] = w["league"].astype(str).apply(normalize_league_name)
    w["_cid"] = [
        norm_search(t) if lg == "Ligue 1" else (club_id(t, lg) or norm_search(t))
        for t, lg in zip(w["team"].astype(str), w["_lg"])
    ]
    w["_mp"] = clean_num(w["matches"]) if "matches" in w.columns else 0.0
    w["_src_rank"] = w["fonte"].map({"API + CSV": 3, "CSV": 2, "API": 1}).fillna(0) if "fonte" in w.columns else 0
    w = w.sort_values(["_mp", "_src_rank"], ascending=False).drop_duplicates(subset=["_cid", "_lg"], keep="first")
    w["team"] = [canonical_team_display(t, lg) for t, lg in zip(w["team"].astype(str), w["_lg"])]
    w["league"] = w["_lg"]
    return w.drop(columns=["_cid", "_lg", "_mp", "_src_rank"], errors="ignore").reset_index(drop=True)

@st.cache_data(show_spinner=False)
def merge_players_cached(df: pd.DataFrame, _tick: int = 0) -> pd.DataFrame:
    if df.empty:
        return df
    w = norm_league(df)
    low = {str(c).strip().lower(): c for c in w.columns}
    pc = next((low[k] for k in ("giocatore", "player", "name", "raw_giocatore") if k in low), None)
    tc = next((low[k] for k in ("squadra", "team", "squad", "raw_squadra") if k in low), None)
    if not pc:
        return w
    merged_map: dict[tuple[str, str, str], dict] = {}
    for _, r in w.iterrows():
        rd = r.to_dict()
        pname = str(rd.get(pc, "")).strip()
        if not pname:
            continue
        tname = str(rd.get(tc, "")).strip() if tc else ""
        lg = normalize_league_name(rd.get("league", "Altro"))
        rd["league"] = lg
        tkey = norm_search(tname) if lg == "Ligue 1" else (club_id(tname, lg) or norm_search(tname))
        key = (lg, tkey, norm_search(pname))
        if key not in merged_map:
            merged_map[key] = dict(rd)
        else:
            prev = merged_map[key]
            for k, v in rd.items():
                if is_missing_val(prev.get(k)) and not is_missing_val(v):
                    prev[k] = v
                elif k in ("Gls", "Ast", "Sh", "SoT", "Fls", "Fld", "Min", "90s") and to_float(prev.get(k), 0.0) == 0.0 and to_float(v, 0.0) > 0.0:
                    prev[k] = v
    return pd.DataFrame(list(merged_map.values())).reset_index(drop=True)

@st.cache_data(show_spinner=False)
def merge_teams_cached(df: pd.DataFrame, _tick: int = 0) -> pd.DataFrame:
    if df.empty or "team" not in df.columns:
        return df
    w = norm_league(df)
    w = w.loc[:, ~w.columns.duplicated(keep="last")].copy()
    w["_lg"] = w["league"].astype(str).apply(normalize_league_name)
    w["_cid"] = [
        norm_search(t) if lg == "Ligue 1" else (club_id(t, lg) or norm_search(t))
        for t, lg in zip(w["team"].astype(str), w["_lg"])
    ]
    num_cols = [
        c for c in [
            "matches", "W", "D", "L", "Pts", "GD", "gf", "ga", "xg", "xga",
            "shots", "shots_conceded", "sot", "fouls_committed", "fouls_suffered",
            "corners", "corners_conceded", "yellow_cards", "assists",
            "raw_SoT%", "raw_SoT/90", "raw_G/SoT",
        ]
        if c in w.columns
    ]
    for c in num_cols:
        w[c] = clean_num(w[c])

    rows = []
    for (_, lg_val), g in w.groupby(["_cid", "_lg"], sort=False):
        team_vals = [canonical_team_display(v, lg_val) for v in g["team"].dropna() if str(v).strip() not in ("", "nan", "None")]
        r = {"team": team_vals[0] if team_vals else "", "league": lg_val}
        for c in g.columns:
            if c in ("team", "league", "_cid", "_lg"):
                continue
            vals = g[c].dropna()
            if c in num_cols:
                nz = vals[vals != 0]
                r[c] = nz.iloc[0] if not nz.empty else (vals.iloc[0] if not vals.empty else 0.0)
            else:
                ne = [v for v in vals if str(v).strip() not in ("", "nan", "None")]
                r[c] = ne[0] if ne else None
        rows.append(r)

    return dedupe_teams_df(pd.DataFrame(rows))

@st.cache_data(show_spinner=False)
def merge_api_and_csv_teams(api_df: pd.DataFrame, csv_df: pd.DataFrame, _tick: int = 0) -> pd.DataFrame:
    a = norm_league(api_df)
    c = norm_league(csv_df)
    if a.empty and c.empty:
        return pd.DataFrame()
    if a.empty:
        return dedupe_teams_df(merge_teams_cached(c, _tick))
    if c.empty:
        return dedupe_teams_df(merge_teams_cached(a, _tick))

    num_cols = [col for col in ["matches","W","D","L","Pts","GD","gf","ga","xg","xga","shots","shots_conceded","sot","fouls_committed","fouls_suffered","corners","corners_conceded","yellow_cards","assists","raw_SoT%","raw_SoT/90","raw_G/SoT"] if col in set(a.columns) | set(c.columns)]

    def _index_df(df_x: pd.DataFrame) -> dict[tuple[str, str], dict]:
        w = df_x.copy()
        w["_lg"] = w["league"].astype(str).apply(normalize_league_name)
        w["_cid"] = [
            norm_search(t) if lg == "Ligue 1" else (club_id(t, lg) or norm_search(t))
            for t, lg in zip(w["team"].astype(str), w["_lg"])
        ]
        for col in num_cols:
            if col in w.columns:
                w[col] = clean_num(w[col])
        out_map: dict[tuple[str, str], dict] = {}
        for _, r in w.iterrows():
            rd = r.to_dict()
            key = (rd["_cid"], rd["_lg"])
            if key not in out_map:
                out_map[key] = rd
            else:
                prev = out_map[key]
                if to_float(rd.get("matches"), 0.0) >= to_float(prev.get("matches"), 0.0):
                    merged = dict(prev)
                    for k, v in rd.items():
                        if k in num_cols:
                            if to_float(v, 0.0) != 0.0 or to_float(merged.get(k), 0.0) == 0.0:
                                merged[k] = v
                        elif str(v or "").strip() not in ("", "nan", "None"):
                            merged[k] = v
                    out_map[key] = merged
        return out_map

    a_map = _index_df(a)
    c_map = _index_df(c)
    all_keys = list(dict.fromkeys(list(a_map.keys()) + list(c_map.keys())))

    merged_rows = []
    for key in all_keys:
        ad = a_map.get(key)
        cd = c_map.get(key)
        if ad and cd:
            row = dict(ad)
            row["fonte"] = "API + CSV"
            for k, v in cd.items():
                if k in ("_cid", "_lg", "league", "team"):
                    continue
                if k in num_cols:
                    if to_float(v, 0.0) != 0.0:
                        row[k] = v
                elif str(v or "").strip() not in ("", "nan", "None"):
                    row[k] = v
        elif ad:
            row = dict(ad)
            row["fonte"] = "API"
        else:
            row = dict(cd)
            row["fonte"] = "CSV"
        lg = normalize_league_name(row.get("league", "Altro"))
        row["team"] = canonical_team_display(row.get("team", ""), lg)
        row["league"] = lg
        merged_rows.append(row)

    out = pd.DataFrame(merged_rows).drop(columns=["_cid", "_lg"], errors="ignore")
    out = out.loc[:, ~out.columns.duplicated(keep="last")].reset_index(drop=True)
    return dedupe_teams_df(out)

def find_team_row(df: pd.DataFrame, name: str, league: str = "") -> dict:
    if df.empty or "team" not in df.columns:
        return {}
    target_lg = normalize_league_name(league, "") if league else ""
    fallback = {}
    for _, r in df.iterrows():
        row_lg = normalize_league_name(r.get("league", ""), "")
        if teams_match(str(r.get("team", "")), name, row_lg or target_lg):
            if not target_lg or row_lg == target_lg:
                return r.to_dict()
            if not fallback:
                fallback = r.to_dict()
    return fallback

def p_metric(row: dict, cands: tuple[str, ...]) -> float:
    low = {re.sub(r"[^a-z0-9%]+", "", str(k).strip().lower()): v for k, v in row.items()}
    for c in cands:
        cn = re.sub(r"[^a-z0-9%]+", "", c.strip().lower())
        for k in (cn, f"raw{cn}"):
            if k in low and not is_missing_val(low[k]):
                v = to_float(low[k], -1.0)
                if v >= 0:
                    return v
    for c in cands:
        cn = re.sub(r"[^a-z0-9%]+", "", c.strip().lower())
        for k, v in low.items():
            if not is_missing_val(v) and (k.endswith(f"__{cn}") or k.endswith(cn)):
                val = to_float(v, -1.0)
                if val >= 0:
                    return val
    return 0.0

def p_metric_opt(row: dict, cands: tuple[str, ...]):
    low = {re.sub(r"[^a-z0-9%]+", "", str(k).strip().lower()): v for k, v in row.items()}
    for c in cands:
        cn = re.sub(r"[^a-z0-9%]+", "", c.strip().lower())
        for k in (cn, f"raw{cn}"):
            if k in low and not is_missing_val(low[k]):
                return to_float(low[k], None)
    for c in cands:
        cn = re.sub(r"[^a-z0-9%]+", "", c.strip().lower())
        for k, v in low.items():
            if not is_missing_val(v) and (k.endswith(f"__{cn}") or k.endswith(cn)):
                return to_float(v, None)
    return None

def team_sot_pg(row: dict, mp: float, fallback_shots_pg: float) -> float:
    if not row:
        return fallback_shots_pg * 0.34
    sot_90 = p_metric(row, ("sot/90",))
    if 0.5 <= sot_90 <= 12.0:
        return sot_90
    sot_tot = p_metric(row, ("sot", "tiri in porta"))
    if sot_tot > 0:
        pg = sot_tot / max(mp, 1.0)
        if 0.5 <= pg <= 12.0:
            return pg
    sot_pct = p_metric(row, ("sot%",))
    if sot_pct > 0 and fallback_shots_pg > 0:
        return fallback_shots_pg * (min(max(sot_pct, 15.0), 60.0) / 100.0)
    return fallback_shots_pg * 0.34

def pos_bucket(row: dict) -> tuple[str, str]:
    low = {re.sub(r"[^a-z0-9%]+", "", str(k).strip().lower()): v for k, v in row.items()}
    raw = next((str(low[k]).strip() for k in ("pos", "posizione", "role", "rawpos") if k in low and str(low[k]).strip().lower() not in ("", "nan", "none", "-")), "MF")
    u = raw.upper()
    if any(t in u for t in ("FW", "ST", "CF", "ATT")): return raw, "FW"
    if any(t in u for t in ("LB", "RB", "WB", "FB", "TERZ")): return raw, "FB"
    if any(t in u for t in ("CB", "DF", "DIF", "DC")): return raw, "CB"
    if any(t in u for t in ("GK", "POR")): return raw, "GK"
    return raw, "MF"

def pick_xi(cands: list[dict], side: str, league: str = "") -> list[dict]:
    s = sorted(cands, key=lambda x: (x["mins"], x["n90"]), reverse=True)
    sel, used = [], set()
    def take(buckets, lim):
        n = 0
        for it in s:
            if n >= lim: break
            k = f"{norm_search(it['player'])}::{club_id(it['team'], league)}"
            if k not in used and it["macro"] in buckets:
                cp = dict(it); cp["xi"] = True; cp["side"] = side
                sel.append(cp); used.add(k); n += 1
    take(("GK",), 1); take(("CB", "FB"), 4); take(("FW",), 2); take(("MF",), 3)
    take(("FW", "MF", "CB", "FB"), max(0, 11 - len(sel)))
    return sel[:11]

def upcoming_fixtures(df: pd.DataFrame, league: str, limit: int = 15) -> pd.DataFrame:
    if df.empty or "league" not in df.columns:
        return pd.DataFrame()
    target = normalize_league_name(league)
    w = df[df["league"].apply(lambda x: normalize_league_name(x) == target)].copy()
    if "status" in w.columns:
        st_u = w["status"].astype(str).str.strip().str.upper()
        w = w[st_u.isin(UPCOMING_ST) | (~st_u.isin(FINISHED_ST) & ~st_u.isin({"", "NAN"}))]
    if "date" in w.columns and not w.empty:
        w["_dt"] = pd.to_datetime(w["date"], errors="coerce", utc=True)
        fut = w[w["_dt"] >= pd.Timestamp.now(tz="UTC").floor("D") - pd.Timedelta(hours=4)]
        w = (fut if not fut.empty else w).sort_values("_dt", na_position="last").drop(columns=["_dt"])
    return w.head(limit).reset_index(drop=True)

def collect_diagnostics(
    league: str,
    avail_t: pd.DataFrame,
    eff_vs: pd.DataFrame,
    fix_df: pd.DataFrame,
    p_cst: pd.DataFrame,
    ref_df: pd.DataFrame,
    tick: int,
) -> dict:
    t_sub = dedupe_teams_df(avail_t[avail_t["league"].apply(lambda x: normalize_league_name(x) == league)]) if not avail_t.empty else pd.DataFrame()
    vs_sub = dedupe_teams_df(eff_vs[eff_vs["league"].apply(lambda x: normalize_league_name(x) == league)]) if not eff_vs.empty else pd.DataFrame()
    fix_sub = upcoming_fixtures(fix_df, league, limit=100)

    t_ids = {club_id(t, league) or norm_search(t) for t in t_sub["team"].dropna().astype(str)} if (not t_sub.empty and "team" in t_sub.columns) else set()
    vs_ids = {club_id(t, league) or norm_search(t) for t in vs_sub["team"].dropna().astype(str)} if (not vs_sub.empty and "team" in vs_sub.columns) else set()

    p_src_d = merge_players_cached(p_cst, tick) if not p_cst.empty else pd.DataFrame()
    p_sub_d = p_src_d[p_src_d["league"].apply(lambda x: normalize_league_name(x) == league)] if (not p_src_d.empty and "league" in p_src_d.columns) else pd.DataFrame()
    p_low = {str(c).strip().lower(): c for c in p_sub_d.columns} if not p_sub_d.empty else {}
    p_tc = next((p_low[k] for k in ("squadra", "team", "squad", "raw_squadra") if k in p_low), None)
    p_team_ids = {club_id(t, league) or norm_search(t) for t in p_sub_d[p_tc].dropna().astype(str)} if (p_tc and not p_sub_d.empty) else set()

    unmatched_fix = []
    if not fix_sub.empty:
        for _, r in fix_sub.iterrows():
            for side_lbl, col_name in (("Casa", "home_team"), ("Trasferta", "away_team")):
                raw_t = str(r.get(col_name, "")).strip()
                if raw_t and (club_id(raw_t, league) or norm_search(raw_t)) not in t_ids:
                    unmatched_fix.append(raw_t)

    miss_vs, low_mp, miss_p = [], [], []
    if not t_sub.empty:
        for _, r in t_sub.iterrows():
            tm = str(r.get("team", "")).strip()
            cid = club_id(tm, league) or norm_search(tm)
            mp_v = to_float(r.get("matches"), 0.0)
            if cid not in vs_ids: miss_vs.append(tm)
            if mp_v < 5: low_mp.append(tm)
            if cid not in p_team_ids: miss_p.append(tm)

    zero_min = 0
    if not p_sub_d.empty:
        for _, r in p_sub_d.iterrows():
            rd = r.to_dict()
            if p_metric(rd, ("min", "minuti", "minutes")) <= 0 and p_metric(rd, ("90s", "anni90", "anni '90")) <= 0:
                zero_min += 1

    low_refs_cnt = 0
    if not ref_df.empty:
        r_low = {str(c).strip().lower(): c for c in ref_df.columns}
        r_mc = next((r_low[k] for k in REF_KEYS["mp"] if k in r_low), None)
        if r_mc:
            low_refs_cnt = int((clean_num(ref_df[r_mc]) < 10).sum())

    return {
        "n_teams": len(t_sub),
        "n_vs": len(t_ids & vs_ids),
        "n_players_teams": len(t_ids & p_team_ids),
        "unmatched_fix": sorted(set(unmatched_fix)),
        "miss_vs": sorted(set(miss_vs)),
        "low_mp": sorted(set(low_mp)),
        "miss_p": sorted(set(miss_p)),
        "zero_min": zero_min,
        "low_refs_cnt": low_refs_cnt,
    }

def ref_multipliers(home: str, away: str, ref_name: str | None, ref_df: pd.DataFrame, fix_df: pd.DataFrame, league: str = "") -> dict:
    out = {
        "cards": 1.0, "fouls": 1.0, "h_fat": 1.0, "a_fat": 1.0, "h_rest": None, "a_rest": None,
        "ref_name": None, "ref_mp": None, "ref_yc": None, "ref_rc": None, "ref_pen": None, "ref_fls": None,
    }
    if ref_name and ref_name != "Nessuno" and not ref_df.empty:
        nc = next((c for c in ref_df.columns if str(c).strip().lower() in REF_KEYS["name"]), None)
        row = next((r.to_dict() for _, r in ref_df.iterrows() if nc and str(r[nc]).strip().lower() == ref_name.lower()), None)
        if row:
            low = {str(k).strip().lower(): k for k in row}
            def gv(grp):
                k = next((low[x] for x in REF_KEYS[grp] if x in low), None)
                return to_float(row.get(k), 0.0) if k else 0.0
            mp = max(0.0, gv("mp"))
            out["ref_name"] = ref_name
            out["ref_mp"] = int(round(mp)) or None
            yc, rc, pen, fls = gv("yc"), gv("rc"), gv("pen"), gv("fls")
            w_prior = 8.0
            if yc > 0:
                yc_adj = (mp * yc + w_prior * 3.8) / (mp + w_prior) if mp > 0 else yc
                out["ref_yc"] = round(yc_adj, 2)
                out["cards"] = max(0.70, min(1.45, yc_adj / 3.8))
            if rc > 0:
                out["ref_rc"] = round(rc, 2)
            if pen > 0:
                out["ref_pen"] = round(pen, 2)
            if fls > 0:
                fls_adj = (mp * fls + w_prior * 24.0) / (mp + w_prior) if mp > 0 else fls
                out["ref_fls"] = round(fls_adj, 2)
                out["fouls"] = max(0.80, min(1.30, fls_adj / 24.0))
    if not fix_df.empty and {"date", "home_team", "away_team"}.issubset(fix_df.columns):
        target_lg = normalize_league_name(league, "") if league else ""
        w_fix = fix_df
        if target_lg and "league" in fix_df.columns:
            lg_sub = fix_df[fix_df["league"].apply(lambda x: normalize_league_name(x, "") == target_lg)]
            if not lg_sub.empty:
                w_fix = lg_sub
        now = pd.Timestamp.now(tz="UTC")
        dt = pd.to_datetime(w_fix["date"], errors="coerce", utc=True)
        for fk, dk, tm in (("h_fat", "h_rest", home), ("a_fat", "a_rest", away)):
            sub = w_fix[
                w_fix["home_team"].astype(str).apply(lambda x: teams_match(x, tm, league)) |
                w_fix["away_team"].astype(str).apply(lambda x: teams_match(x, tm, league))
            ].assign(_dt=dt).dropna(subset=["_dt"])
            sub = sub[sub["_dt"] < now]
            if not sub.empty:
                days = max(0.5, (now - sub.sort_values("_dt", ascending=False).iloc[0]["_dt"]).total_seconds() / 86400.0)
                out[dk] = round(days, 1)
                out[fk] = 0.92 if days < 3.5 else (0.97 if days < 5.0 else 1.0)
    return out

def _ha_splits_from_hist(hist_df: pd.DataFrame, home: str, away: str, league: str) -> dict:
    """Calcola split reali Casa/Trasferta da storico per gol, tiri, corner, falli e gialli."""
    out = {
        "h_n": 0, "h_gf": 0.0, "h_ga": 0.0, "h_sh": 0.0, "h_ck": 0.0, "h_fls": 0.0, "h_yc": 0.0,
        "a_n": 0, "a_gf": 0.0, "a_ga": 0.0, "a_sh": 0.0, "a_ck": 0.0, "a_fls": 0.0, "a_yc": 0.0,
        "lg_h": 1.48, "lg_a": 1.18,
    }
    if hist_df.empty or not {"home_team", "away_team", "FTHG", "FTAG"}.issubset(hist_df.columns):
        return out

    w = hist_df.copy()
    if league and "league" in w.columns:
        sub_lg = w[w["league"].apply(lambda x: normalize_league_name(x, "") == league)]
        if not sub_lg.empty:
            w = sub_lg

    fthg = clean_num(w["FTHG"])
    ftag = clean_num(w["FTAG"])
    valid = (fthg >= 0) & (ftag >= 0)
    w = w[valid].copy()
    if w.empty:
        return out

    fthg = fthg[valid]
    ftag = ftag[valid]
    out["lg_h"] = max(0.9, min(2.1, float(fthg.mean())))
    out["lg_a"] = max(0.7, min(1.8, float(ftag.mean())))

    def _col_num(col_name: str):
        return clean_num(w[col_name]) if col_name in w.columns else None

    hs, as_ = _col_num("HS"), _col_num("AS")
    hc, ac = _col_num("HC"), _col_num("AC")
    hf, af = _col_num("HF"), _col_num("AF")
    hy, ay = _col_num("HY"), _col_num("AY")

    def _mean_pos(series, mask) -> float:
        if series is None or not mask.any():
            return 0.0
        vals = series[mask]
        vals = vals[vals >= 0]
        return float(vals.mean()) if not vals.empty else 0.0

    hm = w["home_team"].astype(str).apply(lambda x: teams_match(x, home, league))
    if hm.any():
        out["h_n"] = int(hm.sum())
        out["h_gf"] = float(fthg[hm].mean())
        out["h_ga"] = float(ftag[hm].mean())
        out["h_sh"] = _mean_pos(hs, hm)
        out["h_ck"] = _mean_pos(hc, hm)
        out["h_fls"] = _mean_pos(hf, hm)
        out["h_yc"] = _mean_pos(hy, hm)

    am = w["away_team"].astype(str).apply(lambda x: teams_match(x, away, league))
    if am.any():
        out["a_n"] = int(am.sum())
        out["a_gf"] = float(ftag[am].mean())
        out["a_ga"] = float(fthg[am].mean())
        out["a_sh"] = _mean_pos(as_, am)
        out["a_ck"] = _mean_pos(ac, am)
        out["a_fls"] = _mean_pos(af, am)
        out["a_yc"] = _mean_pos(ay, am)

    return out

def _shrink_hist(hist_val: float, n_hist: int, base_val: float, k: float = 6.0) -> float:
    if base_val <= 0:
        return hist_val
    if hist_val <= 0 or n_hist <= 0:
        return base_val
    return (n_hist * hist_val + k * base_val) / (n_hist + k)

def _dc_tau(x: int, y: int, lam: float, mu: float, rho: float = -0.10) -> float:
    if x == 0 and y == 0:
        return max(0.2, 1.0 - lam * mu * rho)
    if x == 0 and y == 1:
        return max(0.2, 1.0 + lam * rho)
    if x == 1 and y == 0:
        return max(0.2, 1.0 + mu * rho)
    if x == 1 and y == 1:
        return max(0.2, 1.0 - rho)
    return 1.0

def build_prediction(
    base: dict, home: str, away: str, t_cst: pd.DataFrame, t_vs: pd.DataFrame,
    p_cst: pd.DataFrame, ref_df: pd.DataFrame, fix_df: pd.DataFrame,
    ref_name: str | None, min_ratio: float, only_xi: bool, league: str = "",
    _tick: int = 0, hist_all: pd.DataFrame | None = None,
) -> dict:
    base = base or {}
    target_lg = normalize_league_name(league, "")
    hc, ac = find_team_row(t_cst, home, target_lg), find_team_row(t_cst, away, target_lg)
    hvs, avs = find_team_row(t_vs, home, target_lg), find_team_row(t_vs, away, target_lg)
    api_h = min(max(to_float(base.get("exp_home"), 1.35), 0.35), 2.35)
    api_a = min(max(to_float(base.get("exp_away"), 1.05), 0.30), 2.05)
    h_mp = max(to_float(hc.get("matches"), 0.0), 1.0)
    a_mp = max(to_float(ac.get("matches"), 0.0), 1.0)
    h_vs_mp = max(to_float(hvs.get("matches"), h_mp) if hvs else h_mp, 1.0)
    a_vs_mp = max(to_float(avs.get("matches"), a_mp) if avs else a_mp, 1.0)

    hist_src = hist_all if (hist_all is not None and not hist_all.empty) else fix_df
    mult = ref_multipliers(home, away, ref_name, ref_df, hist_src, target_lg)
    ha = _ha_splits_from_hist(hist_src, home, away, target_lg)

    def rate_pg(row: dict, keys: tuple[str, ...], mp: float, default_pg: float, lo: float, hi: float) -> float:
        if not row:
            return default_pg
        val = p_metric(row, keys)
        if val <= 0:
            return default_pg
        pg = val if (lo <= val <= hi and mp >= 5.0 and val < mp * 0.65) else (val / max(mp, 1.0))
        if pg <= 0:
            return default_pg
        return max(lo, min(hi, pg))

    def quality_boosts(row: dict, mp: float):
        if not row:
            return 1.0, 1.0, 1.0, 33.0
        sh_pg = rate_pg(row, ("shots", "sh"), mp, 11.5, 4.0, 26.0)
        sot_pct = p_metric(row, ("sot%",))
        if sot_pct <= 0:
            sot_tot = p_metric(row, ("sot", "tiri in porta"))
            sot_pct = (sot_tot / max(sh_pg * mp, 1.0) * 100.0) if sot_tot > 0 else 33.0
        g_sot = p_metric(row, ("g/sot",))
        if g_sot <= 0:
            gf = to_float(row.get("gf"), 0.0)
            sot_tot = p_metric(row, ("sot", "tiri in porta"))
            g_sot = (gf / sot_tot * 100.0) if (gf > 0 and sot_tot > 0) else 30.0
        elif g_sot <= 1.0:
            g_sot *= 100.0
        shot_boost = 1.0 + max(-0.20, min(0.25, (sh_pg - 11.5) * 0.02))
        acc_boost = 1.0 + max(-0.15, min(0.20, (min(max(sot_pct, 15.0), 60.0) - 33.0) * 0.005))
        eff_boost = 1.0 + max(-0.15, min(0.20, (min(max(g_sot, 10.0), 65.0) - 30.0) * 0.004))
        return shot_boost, acc_boost, eff_boost, min(max(sot_pct, 15.0), 60.0)

    h_sh_b, h_acc_b, h_eff_b, h_sot_pct = quality_boosts(hc, h_mp)
    a_sh_b, a_acc_b, a_eff_b, a_sot_pct = quality_boosts(ac, a_mp)

    def att_idx(row: dict, mp: float, fb: float, sh_b: float, acc_b: float, eff_b: float, fat: float, ha_n: int, ha_gf: float) -> float:
        if not row:
            return fb * fat
        base_g = to_float(row.get("gf"), 0.0) or to_float(row.get("xg"), 0.0)
        gf_pg = max(0.35, min(3.2, base_g / mp)) if base_g > 0 else fb
        if ha_n > 0:
            gf_pg = _shrink_hist(ha_gf, ha_n, gf_pg, k=6.0)
        return max(0.35, min(3.4, gf_pg * sh_b * acc_b * eff_b * fat))

    def def_idx(row: dict, vs: dict, mp: float, vs_mp: float, fb: float, ha_n: int, ha_ga: float) -> float:
        base_d = fb
        if vs:
            conc = to_float(vs.get("ga"), 0.0) or to_float(vs.get("gf"), 0.0)
            if conc > 0:
                base_d = max(0.35, min(3.2, conc / vs_mp))
        elif row:
            ga = to_float(row.get("ga"), 0.0)
            if ga > 0:
                base_d = max(0.35, min(3.2, ga / mp))
        if ha_n > 0:
            base_d = _shrink_hist(ha_ga, ha_n, base_d, k=6.0)
        return max(0.35, min(3.2, base_d))

    h_att = att_idx(hc, h_mp, api_h, h_sh_b, h_acc_b, h_eff_b, mult["h_fat"], ha["h_n"], ha["h_gf"])
    a_att = att_idx(ac, a_mp, api_a, a_sh_b, a_acc_b, a_eff_b, mult["a_fat"], ha["a_n"], ha["a_gf"])
    a_def = def_idx(ac, avs, a_mp, a_vs_mp, api_h, ha["a_n"], ha["a_ga"])
    h_def = def_idx(hc, hvs, h_mp, h_vs_mp, api_a, ha["h_n"], ha["h_ga"])

    ha_boost_h = 1.04 if ha["h_n"] < 4 else 1.0
    ha_boost_a = 0.96 if ha["a_n"] < 4 else 1.0

    csv_h = max(0.35, min(3.4, (h_att * 0.55 + a_def * 0.45) * ha_boost_h))
    csv_a = max(0.35, min(3.2, (a_att * 0.55 + h_def * 0.45) * ha_boost_a))

    has_csv = bool(hc or ac or hvs or avs)
    min_mp = min(h_mp, a_mp)
    w_csv = min(0.75, max(0.25, min_mp / (min_mp + 8.0))) if has_csv else 0.0
    exp_h = round(max(0.35, min(3.6, (1.0 - w_csv) * api_h + w_csv * csv_h)), 2)
    exp_a = round(max(0.35, min(3.4, (1.0 - w_csv) * api_a + w_csv * csv_a)), 2)

    p1 = px = p2 = o25 = btts = 0.0
    scores = []
    tot_mass = 0.0
    raw_grid = []
    for i in range(7):
        pi = poisson_pmf(i, exp_h)
        for j in range(7):
            pr = pi * poisson_pmf(j, exp_a) * _dc_tau(i, j, exp_h, exp_a, rho=-0.10)
            raw_grid.append((i, j, pr))
            tot_mass += pr
    norm_m = max(tot_mass, 1e-9)
    for i, j, pr_raw in raw_grid:
        pr = pr_raw / norm_m
        p1 += pr if i > j else 0.0
        px += pr if i == j else 0.0
        p2 += pr if i < j else 0.0
        o25 += pr if i + j >= 3 else 0.0
        btts += pr if (i >= 1 and j >= 1) else 0.0
        scores.append((f"{i}-{j}", pr))
    scores.sort(key=lambda x: x[1], reverse=True)

    def cross_volume(own_v: float, opp_conc_v: float, tempo_fb: float, lo: float, hi: float) -> float:
        if own_v > 0 and opp_conc_v > 0:
            val = own_v * 0.55 + opp_conc_v * 0.45
        elif own_v > 0:
            val = own_v * 0.78 + tempo_fb * 0.22
        elif opp_conc_v > 0:
            val = opp_conc_v * 0.78 + tempo_fb * 0.22
        else:
            val = tempo_fb
        return max(lo, min(hi, val))

    h_own_sh_base = rate_pg(hc, ("shots", "sh"), h_mp, 0.0, 4.0, 26.0)
    a_own_sh_base = rate_pg(ac, ("shots", "sh"), a_mp, 0.0, 4.0, 26.0)
    h_own_sh = _shrink_hist(ha["h_sh"], ha["h_n"], h_own_sh_base, k=6.0)
    a_own_sh = _shrink_hist(ha["a_sh"], ha["a_n"], a_own_sh_base, k=6.0)
    h_conc_sh = rate_pg(hvs, ("shots", "sh", "shots_conceded"), h_vs_mp, 0.0, 4.0, 26.0)
    a_conc_sh = rate_pg(avs, ("shots", "sh", "shots_conceded"), a_vs_mp, 0.0, 4.0, 26.0)

    h_sh = round(cross_volume(h_own_sh, a_conc_sh, 11.5 + max(0.0, exp_h - 1.2) * 2.2, 4.5, 25.0), 1)
    a_sh = round(cross_volume(a_own_sh, h_conc_sh, 10.2 + max(0.0, exp_a - 1.1) * 2.0, 4.5, 24.0), 1)

    h_sot_own = team_sot_pg(hc, h_mp, h_sh)
    a_sot_own = team_sot_pg(ac, a_mp, a_sh)
    h_sot_conc = team_sot_pg(hvs, h_vs_mp, a_sh) if hvs else 0.0
    a_sot_conc = team_sot_pg(avs, a_vs_mp, h_sh) if avs else 0.0
    h_sot = round(cross_volume(h_sot_own * (0.85 + 0.15 * h_acc_b), a_sot_conc, h_sh * (h_sot_pct / 100.0), 1.5, 11.5), 1)
    a_sot = round(cross_volume(a_sot_own * (0.85 + 0.15 * a_acc_b), h_sot_conc, a_sh * (a_sot_pct / 100.0), 1.5, 11.0), 1)

    h_fls_own_base = rate_pg(hc, ("fouls_committed", "fls"), h_mp, 0.0, 4.0, 24.0)
    a_fls_own_base = rate_pg(ac, ("fouls_committed", "fls"), a_mp, 0.0, 4.0, 24.0)
    h_fls_own = _shrink_hist(ha["h_fls"], ha["h_n"], h_fls_own_base, k=6.0)
    a_fls_own = _shrink_hist(ha["a_fls"], ha["a_n"], a_fls_own_base, k=6.0)

    h_fld_own = rate_pg(hc, ("fouls_suffered", "fld"), h_mp, 0.0, 4.0, 24.0)
    a_fld_own = rate_pg(ac, ("fouls_suffered", "fld"), a_mp, 0.0, 4.0, 24.0)
    h_vs_fls = rate_pg(hvs, ("fouls_committed", "fls"), h_vs_mp, 0.0, 4.0, 24.0)
    a_vs_fls = rate_pg(avs, ("fouls_committed", "fls"), a_vs_mp, 0.0, 4.0, 24.0)

    h_opp_drawn = (a_fld_own * 0.55 + a_vs_fls * 0.45) if (a_fld_own > 0 and a_vs_fls > 0) else (a_fld_own or a_vs_fls or 12.0)
    a_opp_drawn = (h_fld_own * 0.55 + h_vs_fls * 0.45) if (h_fld_own > 0 and h_vs_fls > 0) else (h_fld_own or h_vs_fls or 12.0)
    h_fls = round(cross_volume(h_fls_own, h_opp_drawn, 12.0, 5.0, 22.0) * mult["fouls"], 1)
    a_fls = round(cross_volume(a_fls_own, a_opp_drawn, 12.0, 5.0, 22.0) * mult["fouls"], 1)

    h_yc_own_base = rate_pg(hc, ("yellow_cards", "crdy"), h_mp, 0.0, 0.2, 5.5)
    a_yc_own_base = rate_pg(ac, ("yellow_cards", "crdy"), a_mp, 0.0, 0.2, 5.5)
    h_yc_own = _shrink_hist(ha["h_yc"], ha["h_n"], h_yc_own_base, k=6.0)
    a_yc_own = _shrink_hist(ha["a_yc"], ha["a_n"], a_yc_own_base, k=6.0)

    h_yc_b = (h_yc_own * 0.65 + (h_opp_drawn * 0.165) * 0.35) if h_yc_own > 0 else (h_fls * 0.165)
    a_yc_b = (a_yc_own * 0.65 + (a_opp_drawn * 0.175) * 0.35) if a_yc_own > 0 else (a_fls * 0.175)
    ref_yc_mult = (mult["ref_yc"] / 4.2) if mult.get("ref_yc") else mult["cards"]
    h_yc_b *= max(0.70, min(1.50, ref_yc_mult))
    a_yc_b *= max(0.70, min(1.50, ref_yc_mult))

    h_ck_own_base = rate_pg(hc, ("corners", "ck"), h_mp, 0.0, 1.0, 12.0)
    a_ck_own_base = rate_pg(ac, ("corners", "ck"), a_mp, 0.0, 1.0, 12.0)
    h_ck_own = _shrink_hist(ha["h_ck"], ha["h_n"], h_ck_own_base, k=6.0)
    a_ck_own = _shrink_hist(ha["a_ck"], ha["a_n"], a_ck_own_base, k=6.0)
    h_ck_conc = rate_pg(hvs, ("corners", "ck", "corners_conceded"), h_vs_mp, 0.0, 1.0, 12.0)
    a_ck_conc = rate_pg(avs, ("corners", "ck", "corners_conceded"), a_vs_mp, 0.0, 1.0, 12.0)
    h_ck = round(cross_volume(h_ck_own, a_ck_conc, 4.2 + max(0.0, h_sh - 11.0) * 0.18, 1.5, 10.5), 1)
    a_ck = round(cross_volume(a_ck_own, h_ck_conc, 3.8 + max(0.0, a_sh - 10.5) * 0.18, 1.5, 10.0), 1)
    tot_ck = round(h_ck + a_ck, 1)

    p_rows, d_rows = [], []
    if not p_cst.empty:
        p_merged = merge_players_cached(p_cst, _tick)
        if target_lg and "league" in p_merged.columns:
            p_merged = p_merged[p_merged["league"].apply(lambda x: normalize_league_name(x, "") == target_lg)].copy()

        low = {str(c).strip().lower(): c for c in p_merged.columns}
        pc = next((low[k] for k in ("giocatore", "player", "name", "raw_giocatore") if k in low), None)
        tc = next((low[k] for k in ("squadra", "team", "squad", "raw_squadra") if k in low), None)
        if pc and tc and not p_merged.empty:
            home_id, away_id = club_id(home, target_lg), club_id(away, target_lg)
            sub_p = p_merged[p_merged[tc].astype(str).apply(lambda t: club_id(t, target_lg) in {home_id, away_id})]
            cand_map: dict[tuple[bool, str], dict] = {}
            for _, r in sub_p.iterrows():
                rd = r.to_dict()
                tid = club_id(str(rd.get(tc, "")).strip(), target_lg)
                if tid == home_id: ish, team_label = True, home
                elif tid == away_id: ish, team_label = False, away
                else: continue
                pname = str(rd[pc]).strip()
                if not pname: continue
                mins = p_metric(rd, ("min", "minuti", "minutes"))
                n90_raw = p_metric(rd, ("90s", "anni90", "anni '90"))
                if mins <= 0 and n90_raw > 0:
                    mins = n90_raw * 90.0
                n90 = max(n90_raw or (mins / 90.0), 0.5)
                raw_pos, macro = pos_bucket(rd)
                gls, ast, sh, sot, fls, fld, crdy = [
                    p_metric(rd, ks) for ks in (
                        ("gls", "gol", "goals"), ("ast", "assist"), ("sh", "tiri", "shots"),
                        ("sot", "tiri in porta"), ("fls", "falli commessi"),
                        ("fld", "falli subiti"), ("crdy", "gialli", "yc"),
                    )
                ]
                w_gol = 2.5 if n90 >= 3.0 else 4.5
                item = {
                    "player": pname, "team": team_label, "ish": ish,
                    "mins": mins, "n90": n90, "pos": raw_pos, "macro": macro,
                    "gol_90": bayes_rate(gls / n90, n90, 0.35 if macro == "FW" else (0.14 if macro == "MF" else 0.04), w_gol),
                    "ast_90": bayes_rate(ast / n90, n90, 0.18 if macro == "MF" else (0.14 if macro == "FW" else 0.06), 4.5),
                    "sh_90": bayes_rate(sh / n90, n90, 2.2 if macro == "FW" else (1.2 if macro == "MF" else 0.4), 5.0),
                    "sot_90": bayes_rate(sot / n90, n90, 0.85 if macro == "FW" else (0.42 if macro == "MF" else 0.14), 5.0),
                    "fls_90": bayes_rate(fls / n90, n90, 1.3 if macro == "MF" else 1.1, 5.0),
                    "fld_90": bayes_rate(fld / n90, n90, 1.6 if macro == "FW" else 1.1, 5.0),
                    "yc_90": bayes_rate(crdy / n90, n90, 0.19 if macro == "MF" else 0.15, 7.0), "xi": False,
                }
                pkey = (ish, norm_search(pname))
                prev = cand_map.get(pkey)
                if prev is None or (item["mins"], item["n90"]) > (prev["mins"], prev["n90"]):
                    cand_map[pkey] = item

            cands = list(cand_map.values())
            h_xi, a_xi = pick_xi([x for x in cands if x["ish"]], f"{home} (C)", target_lg), pick_xi([x for x in cands if not x["ish"]], f"{away} (T)", target_lg)
            xi_keys = {f"{norm_search(x['player'])}::{club_id(x['team'], target_lg)}" for x in h_xi + a_xi}
            max_m = max([x["mins"] for x in cands] + [1.0])

            temp_rows = []
            for it in cands:
                it["xi"] = f"{norm_search(it['player'])}::{club_id(it['team'], target_lg)}" in xi_keys
                ratio = it["mins"] / max_m
                if (only_xi and not it["xi"]) or (not only_xi and ratio < min_ratio):
                    continue
                opp = [o for o in (a_xi if it["ish"] else h_xi) if o["macro"] != "GK"]
                opp_fls = sum(o["fls_90"] for o in opp) / len(opp) if opp else 1.2
                opp_fld = sum(o["fld_90"] for o in opp) / len(opp) if opp else 1.2
                opp_yc = sum(o["yc_90"] for o in opp) / len(opp) if opp else 0.16
                tg = exp_h if it["ish"] else exp_a
                min_factor = 0.92 if it["xi"] else max(0.35, min(0.85, ratio))
                eg_raw = it["gol_90"] * max(0.75, min(1.30, tg / 1.35)) * min_factor
                ea = round(min(0.95, it["ast_90"] * max(0.75, min(1.25, tg / 1.35)) * min_factor), 2)
                esh_raw = it["sh_90"] * ((h_sh if it["ish"] else a_sh) / 11.5) * min_factor
                esot = round(min(3.8, it["sot_90"] * ((h_sot if it["ish"] else a_sot) / max((h_sot_own if it["ish"] else a_sot_own), 3.5)) * min_factor), 2)
                efls = round(min(5.0, it["fls_90"] * max(0.75, min(1.40, opp_fld / 1.25)) * min_factor), 2)
                efld = round(min(5.5, it["fld_90"] * max(0.75, min(1.40, opp_fls / 1.20)) * min_factor), 2)
                yc_duel = max(0.75, min(1.45, (opp_fld / 1.25) * 0.65 + (opp_yc / 0.18) * 0.35))
                eyc = round(max(0.0, min(1.25, it["yc_90"] * yc_duel * max(0.65, min(1.5, mult["cards"])) * min_factor)), 2)
                pyc = round((1.0 - math.exp(-eyc)) * 100.0, 1)
                temp_rows.append({
                    "_ish": it["ish"], "_esh_raw": esh_raw, "_eg_raw": eg_raw,
                    "Giocatore": it["player"], "Squadra": it["team"], "Macro": it["macro"], "Min %": f"{round(ratio*100,1)}%",
                    "Gol Attesi": eg_raw, "Assist Attesi": ea, "Tiri Attesi": esh_raw, "SoT Attesi": esot,
                    "Falli Commessi Attesi": efls, "Falli Subiti Attesi": efld, "Prob. Giallo (%)": pyc,
                })
                if opp and it["macro"] in ("FW", "MF", "CB", "FB"):
                    mo = max(opp, key=lambda o: (o["fls_90"] + o["fld_90"] * 0.6))
                    d_rows.append({"Duello": f"{it['player']} ({it['pos']}) vs {mo['player']} ({mo['pos']})", "Squadra": it["team"],
                                   "Falli Commessi Attesi": efls, "Falli Subiti Attesi": efld, "Prob. Giallo (%)": pyc})

            for is_h_flag, target_sh, target_g in ((True, h_sh, exp_h), (False, a_sh, exp_a)):
                side_rows = [r for r in temp_rows if r["_ish"] == is_h_flag]
                s_sum = sum(r["_esh_raw"] for r in side_rows)
                sh_scale = min(1.15, (target_sh * 0.88) / s_sum) if s_sum > 0 else 1.0
                g_sum = sum(r["_eg_raw"] for r in side_rows)
                g_scale = max(0.75, min(1.25, target_g / g_sum)) if g_sum > 0 else 1.0
                for r in side_rows:
                    clean_r = {k: v for k, v in r.items() if not k.startswith("_")}
                    clean_r["Tiri Attesi"] = round(min(6.5, r["_esh_raw"] * sh_scale), 2)
                    clean_r["Gol Attesi"] = round(min(1.6, r["_eg_raw"] * (0.65 + 0.35 * g_scale)), 2)
                    p_rows.append(clean_r)

    return {
        "exp_h": exp_h, "exp_a": exp_a,
        "p1": round(p1 * 100, 1), "px": round(px * 100, 1), "p2": round(p2 * 100, 1),
        "o25": round(o25 * 100, 1), "btts": round(btts * 100, 1),
        "scores": [{"score": s, "prob": round(pr * 100, 1)} for s, pr in scores[:5]],
        "h_sh": h_sh, "a_sh": a_sh, "h_sot": h_sot, "a_sot": a_sot,
        "h_fls": h_fls, "a_fls": a_fls,
        "h_yc": round(max(0.4, min(6.0, h_yc_b)), 1), "a_yc": round(max(0.4, min(6.0, a_yc_b)), 1),
        "ck": (h_ck, a_ck, tot_ck), "mult": mult,
        "players": pd.DataFrame(p_rows), "duels": pd.DataFrame(d_rows),
    }

@st.cache_data(show_spinner=False)
def cached_matchup_prediction(
    league: str,
    home: str,
    away: str,
    ref_name: str | None,
    min_ratio: float,
    only_xi: bool,
    _avail_t: pd.DataFrame,
    _players_df: pd.DataFrame,
    _eff_vs: pd.DataFrame,
    _p_cst: pd.DataFrame,
    _ref_df: pd.DataFrame,
    _hist_all: pd.DataFrame,
    _tick: int,
) -> dict:
    base = analyze_matchup(_avail_t, _players_df, league, home, away)
    return build_prediction(
        base, home, away, _avail_t, _eff_vs, _p_cst,
        _ref_df, _hist_all, ref_name, min_ratio, only_xi, league, _tick,
        hist_all=_hist_all,
    )

def render_cmp_table(home: str, away: str, rows: list[tuple[str, float, float, float | None, int]]):
    body = []
    for label, hv, av, tot_override, dec in rows:
        tot_v = (hv + av) if tot_override is None else tot_override
        body.append(
            f"<tr>"
            f"<td><strong>{label}</strong></td>"
            f"<td class='num-c'>{hv:.{dec}f}</td>"
            f"<td class='num-c'>{av:.{dec}f}</td>"
            f"<td class='num-tot'>{tot_v:.{dec}f}</td>"
            f"</tr>"
        )
    st.markdown(
        f"<table class='cmp-table'><thead><tr>"
        f"<th>Metrica</th><th style='text-align:center'>{home}</th>"
        f"<th style='text-align:center'>{away}</th>"
        f"<th style='text-align:right'>Totale</th>"
        f"</tr></thead><tbody>{''.join(body)}</tbody></table>",
        unsafe_allow_html=True,
    )

tick = st.session_state["db_tick"]
teams_df, teams_vs_df, players_df = load_tbl("teams_stats", tick), load_tbl("teams_vs_stats", tick), load_tbl("players_stats", tick)
fix_df, hist_df = load_tbl("fixtures", tick), load_tbl("fixtures_history", tick)
p_cst, t_cst, t_vs_cst = load_tbl("custom_players", tick), load_tbl("custom_teams", tick), load_tbl("custom_teams_vs", tick)
ref_df = load_tbl("referees_stats", tick)

avail_t = merge_api_and_csv_teams(teams_df, t_cst, tick)
extra_l = sorted({
    normalize_league_name(x)
    for x in (avail_t["league"].dropna().unique() if not avail_t.empty else [])
    if normalize_league_name(x) not in CORE_LEAGUES
    and normalize_league_name(x) != "Altro"
    and not NOISE_LEAGUE_RE.search(str(x))
})
leagues = CORE_LEAGUES + extra_l
eff_vs = merge_api_and_csv_teams(teams_vs_df, t_vs_cst, tick)
hist_all = pd.concat([d for d in (hist_df, fix_df) if not d.empty], ignore_index=True) if (not hist_df.empty or not fix_df.empty) else pd.DataFrame()

with st.sidebar:
    st.header("Dati & Import")
    if st.button("🔄 Aggiorna API", width="stretch"):
        with st.spinner("Aggiornamento API..."):
            res = update_all_data()
        st.session_state["last_api_res"] = res
        bump_db(); st.rerun()
    if st.session_state.get("last_api_res"):
        with st.expander("Esito API", expanded=False):
            for k, v in st.session_state["last_api_res"].items():
                st.caption(f"**{k}:** {v}")
    if st.button("🧹 Deduplica DB", width="stretch"):
        for tbl, src in (
            ("teams_stats", teams_df),
            ("custom_teams", t_cst),
            ("teams_vs_stats", teams_vs_df),
            ("custom_teams_vs", t_vs_cst),
        ):
            if not src.empty:
                safe_save(merge_teams_cached(src, tick), tbl)
        if not p_cst.empty:
            safe_save(merge_players_cached(p_cst, tick), "custom_players")
        bump_db(); st.rerun()
    if st.button("🧹 VACUUM DB", width="stretch"):
        vacuum_database(); bump_db(); st.rerun()
    lg_sel = st.selectbox("Campionato file", ["Auto / Dal file"] + CORE_LEAGUES)
    up = st.file_uploader("CSV / XLS / HTML", type=["csv", "xlsx", "xls", "html", "htm"], accept_multiple_files=True)
    if up and st.button("💾 Salva nel DB", width="stretch"):
        fd_fix, fd_t, agg_t, agg_vs, pl_frames = [], [], [], [], []
        for f in up:
            raw = read_upload(f.name, f.getvalue())
            lg = detect_league(f.name, lg_sel, raw)
            if is_fd_csv(raw):
                fx, tm = transform_fd(raw, lg)
                if not fx.empty: fd_fix.append(fx)
                if not tm.empty: fd_t.append(tm)
            elif {"squadra", "team", "squad", "club"} & {str(c).strip().lower() for c in raw.columns} and not ({"giocatore", "player", "name"} & {str(c).strip().lower() for c in raw.columns}):
                is_opp = any(k in f.name.lower() for k in ("avv", "vs", "concesse"))
                tn = norm_teams_tbl(raw, lg, is_opp)
                if not tn.empty: (agg_vs if is_opp else agg_t).append(tn)
            else:
                np = normalize_players_csv(raw)
                if not np.empty:
                    np["league"] = lg; pl_frames.append(np)
        if fd_fix:
            nh = pd.concat(fd_fix, ignore_index=True)
            save_dataframe(pd.concat([hist_df, nh], ignore_index=True).drop_duplicates(["league","date","home_team","away_team"], keep="last"), "fixtures_history")
            save_dataframe(pd.concat([fix_df, nh], ignore_index=True).drop_duplicates(["league","date","home_team","away_team"], keep="last"), "fixtures")
        if fd_t + agg_t:
            nt = merge_teams_cached(pd.concat(fd_t + agg_t, ignore_index=True), tick)
            save_dataframe(upsert_league(t_cst, nt), "custom_teams"); save_dataframe(upsert_league(teams_df, nt), "teams_stats")
        if agg_vs:
            nv = merge_teams_cached(pd.concat(agg_vs, ignore_index=True), tick)
            save_dataframe(upsert_league(t_vs_cst, nv), "custom_teams_vs"); safe_save(upsert_league(teams_vs_df, nv), "teams_vs_stats")
        if pl_frames:
            combined_p = merge_players_cached(pd.concat([p_cst] + pl_frames, ignore_index=True), tick)
            save_dataframe(combined_p, "custom_players")
        bump_db(); st.rerun()
    ref_f = st.file_uploader("Arbitri CSV/XLSX", type=["csv", "xlsx"], key="ref_up")
    if ref_f and st.button("Salva Arbitri", width="stretch"):
        save_dataframe(read_upload(ref_f.name, ref_f.getvalue()), "referees_stats"); bump_db(); st.rerun()

    lg_diag_sb = st.session_state.get("t1_lg", leagues[0])
    diag_sb = collect_diagnostics(lg_diag_sb, avail_t, eff_vs, fix_df, p_cst, ref_df, tick)
    with st.expander(f"🩺 Qualità dati ({lg_diag_sb})", expanded=False):
        st.caption(f"Squadre: {diag_sb['n_teams']} · vs: {diag_sb['n_vs']} · XI/giocatori: {diag_sb['n_players_teams']}")
        if diag_sb["unmatched_fix"]:
            st.caption("⚠️ Fixture non allineate: " + ", ".join(diag_sb["unmatched_fix"][:6]))
        if diag_sb["miss_vs"]:
            st.caption("⚠️ Senza vs: " + ", ".join(diag_sb["miss_vs"][:6]))
        if diag_sb["low_mp"]:
            st.caption("⚠️ <5 partite: " + ", ".join(diag_sb["low_mp"][:6]))
        if diag_sb["zero_min"]:
            st.caption(f"⚠️ Giocatori Min/90s=0: {diag_sb['zero_min']}")
        if diag_sb["low_refs_cnt"]:
            st.caption(f"⚠️ Arbitri <10 match: {diag_sb['low_refs_cnt']}")

tab1, tab2, tab3, tab4 = st.tabs(["⚔️ Incrocio", "📊 Classifiche", "🏃 Giocatori", "⚖️ Arbitri"])

with tab1:
    lg = st.selectbox("Campionato", leagues, key="t1_lg")
    t_list = unique_league_teams(avail_t, lg)
    if len(t_list) < 2:
        st.info(f"Carica almeno 2 squadre per {lg}.")
    else:
        up_fix = upcoming_fixtures(fix_df, lg)
        fix_map: dict[str, tuple[str, str] | None] = {"Manuale": None}
        fix_opts = ["Manuale"]
        for _, r in up_fix.iterrows():
            h_raw = str(r.get("home_team", "")).strip()
            a_raw = str(r.get("away_team", "")).strip()
            lbl = f"{str(r.get('date', ''))[:10]} | {h_raw} vs {a_raw}"
            fix_opts.append(lbl)
            fix_map[lbl] = (h_raw, a_raw)

        fix_key = f"t1_fix_{lg}"
        hk, ak = f"t1_h_{lg}", f"t1_a_{lg}"
        prev_fix_key = f"t1_prev_fix_{lg}"

        def _sync_from_fixture():
            sel = st.session_state.get(fix_key)
            pair = fix_map.get(sel)
            if not pair:
                return
            h_raw, a_raw = pair
            ih = find_team_index(t_list, h_raw, lg)
            ia = find_team_index(t_list, a_raw, lg)
            if ia == ih and len(t_list) > 1:
                ia = (ih + 1) % len(t_list)
            st.session_state[hk] = t_list[ih]
            st.session_state[ak] = t_list[ia]

        ch = st.selectbox("Partita in programma", fix_opts, key=fix_key, on_change=_sync_from_fixture)

        if ch != "Manuale" and st.session_state.get(prev_fix_key) != ch:
            st.session_state[prev_fix_key] = ch
            _sync_from_fixture()
        elif ch == "Manuale":
            st.session_state[prev_fix_key] = "Manuale"

        if st.session_state.get(hk) not in t_list:
            st.session_state[hk] = t_list[0]
        if st.session_state.get(ak) not in t_list:
            st.session_state[ak] = t_list[min(1, len(t_list) - 1)]

        c1, c2, c3, c4 = st.columns(4)
        h = c1.selectbox("Casa", t_list, key=hk)
        a = c2.selectbox("Trasferta", t_list, key=ak)
        ref_col = next((c for c in ref_df.columns if str(c).strip().lower() in REF_KEYS["name"]), None) if not ref_df.empty else None
        ref_opts = ["Nessuno"] + (sorted(ref_df[ref_col].dropna().astype(str).unique()) if ref_col else [])
        ref = c3.selectbox("Arbitro", ref_opts, key=f"t1_ref_{lg}")
        xi_mode = c4.selectbox("Giocatori", ["Probabile XI", "Tutti sopra soglia"], key=f"t1_xi_{lg}")
        min_r = st.slider("Soglia minuti %", 0, 95, 70, 5, key=f"t1_min_{lg}") / 100.0

        pair = fix_map.get(ch)
        if pair:
            h_raw, a_raw = pair
            if not teams_match(h, h_raw, lg) or not teams_match(a, a_raw, lg):
                st.caption(f"⚠️ Allineamento parziale con la fixture ({h_raw} vs {a_raw}): verifica i nomi in Classifiche / CLUB_GROUPS.")

        if h == a:
            st.warning("Seleziona due squadre diverse per Casa e Trasferta.")
        else:
            try:
                hyb = cached_matchup_prediction(
                    lg, h, a, None if ref == "Nessuno" else ref, min_r, xi_mode == "Probabile XI",
                    avail_t, players_df, eff_vs, p_cst, ref_df, hist_all, tick,
                )
                p1, px, p2 = hyb["p1"], hyb["px"], hyb["p2"]

                fav_txt = f"Favorita: {h}" if p1 > p2 + 6 else (f"Favorita: {a}" if p2 > p1 + 6 else "Equilibrata")
                pace_txt = "Match aperto (gol probabili)" if hyb["o25"] >= 60 else "Match più chiuso"
                ref_txt = f"Arbitro: {ref}" if ref != "Nessuno" else "Arbitro: media lega"
                st.markdown(
                    f'<div class="match-banner"><div><strong>{h}</strong> <span style="opacity:.6">vs</span> <strong>{a}</strong>'
                    f'<div style="font-size:.85rem;opacity:.78">{lg} · {ref_txt} · Filtro: {xi_mode}</div></div>'
                    f'<div style="text-align:right"><span style="font-weight:700">{fav_txt}</span><div style="font-size:.85rem;opacity:.78">{pace_txt}</div></div></div>',
                    unsafe_allow_html=True,
                )

                st.markdown('<div class="sec-lbl">Esito &amp; Gol attesi</div>', unsafe_allow_html=True)
                b1, bx, b2 = st.columns(3)
                b1.metric(f"Vince {h} (1)", f"{p1}%")
                bx.metric("Pareggio (X)", f"{px}%")
                b2.metric(f"Vince {a} (2)", f"{p2}%")
                st.markdown(
                    f'<div class="bar-1x2">'
                    f'<div style="width:{max(p1,4)}%;background:#2e7d32">1 · {p1}%</div>'
                    f'<div style="width:{max(px,4)}%;background:#616161">X · {px}%</div>'
                    f'<div style="width:{max(p2,4)}%;background:#c62828">2 · {p2}%</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(f"Gol attesi {h}", f"{hyb['exp_h']:.2f}")
                m2.metric(f"Gol attesi {a}", f"{hyb['exp_a']:.2f}")
                m3.metric("Over 2.5 (3+ gol)", f"{hyb['o25']}%")
                m4.metric("Goal", f"{hyb['btts']}%")

                st.markdown('<div class="sec-lbl">Risultati esatti più probabili</div>', unsafe_allow_html=True)
                cards_html = "".join(
                    f'<div class="score-card"><div class="score-rank">#{i+1}</div>'
                    f'<div class="score-val">{sc["score"]}</div>'
                    f'<div class="score-prob">{sc["prob"]}%</div></div>'
                    for i, sc in enumerate(hyb["scores"])
                )
                st.markdown(f'<div class="score-grid">{cards_html}</div>', unsafe_allow_html=True)

                st.markdown('<div class="sec-lbl">Volume di gioco &amp; Disciplina (media match)</div>', unsafe_allow_html=True)
                render_cmp_table(
                    h, a,
                    [
                        ("Tiri totali", hyb["h_sh"], hyb["a_sh"], None, 1),
                        ("Tiri in porta", hyb["h_sot"], hyb["a_sot"], None, 1),
                        ("Corner", hyb["ck"][0], hyb["ck"][1], hyb["ck"][2], 1),
                        ("Falli", hyb["h_fls"], hyb["a_fls"], None, 1),
                        ("Cartellini gialli", hyb["h_yc"], hyb["a_yc"], None, 1),
                    ],
                )

                pdf = hyb["players"]
                if not pdf.empty:
                    st.markdown('<div class="sec-lbl">Giocatori attesi</div>', unsafe_allow_html=True)
                    pt1, pt2, pt3, pt4, pt5, pt6, pt7, pt8 = st.tabs(["⚽ Gol", "🤝 Assist", "🎯 Tiri", "🥅 SoT Attesi", "🟨 Gialli", "🛑 Falli F.", "🩹 Falli S.", "⚔️ Duelli"])
                    gol_df = pdf[(pdf["Macro"] != "CB") | (pdf["Gol Attesi"] >= 0.25)].sort_values("Gol Attesi", ascending=False)
                    pt1.dataframe(gol_df[["Giocatore", "Squadra", "Gol Attesi", "Min %"]].head(10), hide_index=True, width="stretch")
                    pt2.dataframe(pdf.sort_values("Assist Attesi", ascending=False)[["Giocatore", "Squadra", "Assist Attesi", "Min %"]].head(10), hide_index=True, width="stretch")
                    pt3.dataframe(pdf.sort_values("Tiri Attesi", ascending=False)[["Giocatore", "Squadra", "Tiri Attesi", "Min %"]].head(10), hide_index=True, width="stretch")
                    pt4.dataframe(pdf.sort_values("SoT Attesi", ascending=False)[["Giocatore", "Squadra", "SoT Attesi", "Min %"]].head(10), hide_index=True, width="stretch")
                    pt5.dataframe(
                        pdf.sort_values("Prob. Giallo (%)", ascending=False)[["Giocatore", "Squadra", "Prob. Giallo (%)", "Min %"]].head(10),
                        hide_index=True,
                        width="stretch",
                        column_config={"Prob. Giallo (%)": st.column_config.ProgressColumn("Prob. Giallo (%)", min_value=0, max_value=100, format="%.1f%%")},
                    )
                    pt6.dataframe(pdf.sort_values("Falli Commessi Attesi", ascending=False)[["Giocatore", "Squadra", "Falli Commessi Attesi", "Min %"]].head(10), hide_index=True, width="stretch")
                    pt7.dataframe(pdf.sort_values("Falli Subiti Attesi", ascending=False)[["Giocatore", "Squadra", "Falli Subiti Attesi", "Min %"]].head(10), hide_index=True, width="stretch")
                    pt8.dataframe(hyb["duels"].head(12), hide_index=True, width="stretch")
                else:
                    st.caption(f"Nessun giocatore caricato per {lg} su {h} / {a}.")
            except Exception as err:
                st.error("Errore durante il calcolo dell'incrocio:")
                st.exception(err)

with tab2:
    lg_c = st.selectbox("Campionato", leagues, key="t2_lg")
    sub_c1, sub_c2 = st.tabs(["Squadre (API + CSV)", "Avversari (vs)"])
    vt = dedupe_teams_df(avail_t[avail_t["league"].apply(lambda x: normalize_league_name(x) == lg_c)]) if not avail_t.empty else pd.DataFrame()
    if not vt.empty:
        cols_t = [c for c in (["team", "fonte"] + TEAM_COLS[1:]) if c in vt.columns]
        sort_t = [c for c in ("Pts", "GD", "gf") if c in vt.columns]
        vt_show = vt.sort_values(sort_t, ascending=False) if sort_t else vt
        sub_c1.dataframe(vt_show[cols_t], hide_index=True, width="stretch")
    else:
        sub_c1.info("Nessun dato squadra disponibile per questo campionato.")
    vv = dedupe_teams_df(eff_vs[eff_vs["league"].apply(lambda x: normalize_league_name(x) == lg_c)]) if not eff_vs.empty else pd.DataFrame()
    if not vv.empty:
        cols_v = [c for c in (["team", "fonte"] + VS_COLS[1:]) if c in vv.columns]
        sub_c2.dataframe(vv[cols_v], hide_index=True, width="stretch")
    else:
        sub_c2.info("Nessun dato avversari (vs) disponibile per questo campionato.")

with tab3:
    src = p_cst if not p_cst.empty else players_df
    if src.empty:
        st.info("Nessun giocatore caricato.")
    else:
        f_col1, f_col2 = st.columns([2, 1])
        q_player = f_col1.text_input("🔎 Cerca giocatore o squadra", placeholder="Es. Haaland, Yamal, Newcastle...", key="t3_q")
        lg_opts = ["Tutti"] + (sorted({normalize_league_name(x) for x in src["league"].dropna().astype(str)}) if "league" in src.columns else [])
        lg_p = f_col2.selectbox("Campionato", lg_opts, key="t3_lg")

        w_p = merge_players_cached(src, tick)
        if lg_p != "Tutti" and "league" in w_p.columns:
            w_p = w_p[w_p["league"].apply(lambda x: normalize_league_name(x) == lg_p)]
        if q_player.strip():
            qn = norm_search(q_player)
            cols_s = [c for c in ("Giocatore", "Player", "Squadra", "Team", "Pos") if c in w_p.columns]
            mask = pd.Series(False, index=w_p.index)
            for c in cols_s:
                mask = mask | w_p[c].astype(str).apply(lambda x: qn in norm_search(x))
            w_p = w_p[mask]

        disp_rows = []
        for _, r in w_p.head(200).iterrows():
            rd = r.to_dict()
            disp_rows.append({
                "Giocatore": p_metric_opt(rd, ("giocatore", "player", "name")) or rd.get("Giocatore"),
                "Pos": pos_bucket(rd)[0],
                "Squadra": rd.get("Squadra") or rd.get("Team") or rd.get("Squad"),
                "Campionato": rd.get("league"),
                "Gls": p_metric_opt(rd, ("gls", "gol", "goals")),
                "Ast": p_metric_opt(rd, ("ast", "assist")),
                "Sh": p_metric_opt(rd, ("sh", "tiri", "shots")),
                "SoT": p_metric_opt(rd, ("sot", "tiri in porta")),
                "Fls": p_metric_opt(rd, ("fls", "falli commessi")),
                "Fld": p_metric_opt(rd, ("fld", "falli subiti")),
            })
        st.caption(f"Risultati: {len(w_p)}")
        st.dataframe(pd.DataFrame(disp_rows), hide_index=True, width="stretch")

with tab4:
    if ref_df.empty:
        st.info("Nessun arbitro caricato.")
    else:
        q_ref = st.text_input("🔎 Cerca arbitro", placeholder="Es. Orsato, Taylor, Turpin...", key="t4_q")
        w_r = ref_df.copy()
        if q_ref.strip():
            qn = norm_search(q_ref)
            mask = pd.Series(False, index=w_r.index)
            for c in w_r.columns:
                mask = mask | w_r[c].astype(str).apply(lambda x: qn in norm_search(x))
            w_r = w_r[mask]
        st.caption(f"Risultati: {len(w_r)}")
        st.dataframe(w_r, hide_index=True, width="stretch")
