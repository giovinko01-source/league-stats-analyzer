import json
import os
import sqlite3
import threading
import time
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "football_stats.db"

ALLOWED_TABLES = {
    "teams_stats",
    "teams_vs_stats",
    "players_stats",
    "fixtures",
    "fixtures_history",
    "custom_players",
    "custom_teams",
    "custom_teams_vs",
    "referees_stats",
}

_THREAD_LOCK = threading.Lock()
_DEFAULT_RETRIES = 6
_BASE_BACKOFF_SEC = 0.15


class _FileLock:
    """Lock inter-processo leggero via file esclusivo (compatibile Windows/Linux)."""

    def __init__(self, target_path: Path, timeout: float = 15.0):
        self.lock_path = Path(f"{target_path}.lock")
        self.timeout = timeout
        self._fd: int | None = None

    def acquire(self) -> None:
        deadline = time.monotonic() + self.timeout
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
        while True:
            try:
                self._fd = os.open(str(self.lock_path), flags)
                os.write(self._fd, str(os.getpid()).encode("ascii", errors="ignore"))
                return
            except FileExistsError:
                try:
                    age = time.time() - self.lock_path.stat().st_mtime
                    if age > 120:
                        self.lock_path.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timeout in attesa del lock DB: {self.lock_path}")
                time.sleep(0.05)

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        try:
            self.lock_path.unlink(missing_ok=True)
        except OSError:
            pass

    def __enter__(self):
        _THREAD_LOCK.acquire()
        try:
            self.acquire()
        except Exception:
            _THREAD_LOCK.release()
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.release()
        finally:
            _THREAD_LOCK.release()


def get_connection(timeout: float = 30.0) -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=timeout, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)};")
    conn.execute("PRAGMA temp_store=MEMORY;")
    return conn


def _run_with_retry(fn, retries: int = _DEFAULT_RETRIES):
    last_err = None
    for attempt in range(retries):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "locked" in msg or "busy" in msg:
                last_err = exc
                time.sleep(_BASE_BACKOFF_SEC * (2 ** attempt))
                continue
            raise
    raise last_err


def _dedupe_columns_keep_last(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [
            "__".join(str(x).strip() for x in col if str(x).strip() and "unnamed" not in str(x).lower())
            for col in out.columns
        ]
    out.columns = [str(c).strip() or f"col_{i}" for i, c in enumerate(out.columns)]
    if out.columns.duplicated().any():
        out = out.loc[:, ~out.columns.duplicated(keep="last")].copy()
    return out.reset_index(drop=True)


def _auto_clean_dataframe(df: pd.DataFrame, table_name: str | None = None) -> pd.DataFrame:
    """Pulizia automatica: colonne, righe vuote, league, duplicati e tipi SQLite."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = _dedupe_columns_keep_last(df)
    out = out.dropna(how="all").reset_index(drop=True)
    if out.empty:
        return pd.DataFrame()

    if "league" in out.columns:
        out["league"] = (
            out["league"]
            .fillna("Altro")
            .astype(str)
            .str.strip()
            .replace({"": "Altro", "None": "Altro", "nan": "Altro"})
        )

    dedup_map = {
        "referees_stats": ["arbitro"],
        "fixtures": ["league", "date", "home_team", "away_team"],
        "fixtures_history": ["league", "date", "home_team", "away_team"],
        "teams_stats": ["league", "team"],
        "teams_vs_stats": ["league", "team"],
        "custom_teams": ["league", "team"],
        "custom_teams_vs": ["league", "team"],
    }
    subset = [c for c in dedup_map.get(table_name or "", []) if c in out.columns]
    if subset:
        out = out.drop_duplicates(subset=subset, keep="last").reset_index(drop=True)

    for col in list(out.columns):
        s = out[col]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, -1]
        dtype_str = str(s.dtype)
        if s.dtype == object or dtype_str == "string" or "object" in dtype_str:
            out[col] = s.map(
                lambda v: None
                if v is None or (isinstance(v, float) and pd.isna(v))
                else (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple, set)) else v)
            )
    return out


def save_dataframe(df: pd.DataFrame, table_name: str) -> None:
    if table_name not in ALLOWED_TABLES:
        raise ValueError(f"Tabella non consentita: {table_name}")

    clean_df = _auto_clean_dataframe(df, table_name=table_name)

    def _write():
        with _FileLock(DB_PATH):
            conn = get_connection()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                if clean_df.empty:
                    conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
                else:
                    clean_df.to_sql(table_name, conn, if_exists="replace", index=False)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    _run_with_retry(_write)


def load_dataframe(table_name: str) -> pd.DataFrame:
    if table_name not in ALLOWED_TABLES:
        raise ValueError(f"Tabella non consentita: {table_name}")

    def _read():
        conn = get_connection()
        try:
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (table_name,),
            ).fetchone()
            if not exists:
                return pd.DataFrame()
            return pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)
        finally:
            conn.close()

    df = _run_with_retry(_read)
    return _dedupe_columns_keep_last(df)


def vacuum_database() -> None:
    """Compatta il file SQLite e ripulisce i file WAL residui se non in uso."""
    def _vacuum():
        with _FileLock(DB_PATH):
            conn = get_connection()
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                conn.execute("VACUUM;")
                conn.commit()
            finally:
                conn.close()

    _run_with_retry(_vacuum)
