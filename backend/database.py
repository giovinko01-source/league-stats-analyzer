import io
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
import pandas as pd

try:
    import streamlit as st
except Exception:  # pragma: no cover
    st = None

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
    "serie_a",
    "premier_league",
    "la_liga",
    "bundesliga",
    "ligue_1",
    "eredivisie",
    "champions_league",
}

_THREAD_LOCK = threading.Lock()
_PG_INIT_DONE = False
_DEFAULT_RETRIES = 6
_BASE_BACKOFF_SEC = 0.15


def _get_database_url() -> str | None:
    if st is not None:
        try:
            url = st.secrets.get("DATABASE_URL")
            if url and str(url).strip():
                return str(url).strip()
        except Exception:
            pass
    env_url = os.getenv("DATABASE_URL")
    return env_url.strip() if env_url and env_url.strip() else None


def _use_postgres() -> bool:
    url = _get_database_url()
    return bool(url and url.startswith(("postgres://", "postgresql://")))


def _import_psycopg():
    try:
        import psycopg2
        return psycopg2
    except ImportError as exc:
        raise RuntimeError(
            "DATABASE_URL Postgres configurata ma 'psycopg2-binary' non e' installato. "
            "Aggiungi 'psycopg2-binary' in requirements.txt."
        ) from exc


def _pg_connect(timeout: float = 30.0):
    psycopg2 = _import_psycopg()
    url = _get_database_url()
    kwargs = {"connect_timeout": int(max(5, timeout))}
    if "sslmode=" not in (url or ""):
        kwargs["sslmode"] = "require"
    return psycopg2.connect(url, **kwargs)


def _pg_ensure_table(conn) -> None:
    global _PG_INIT_DONE
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS app_tables (
                table_name TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
    conn.commit()
    _PG_INIT_DONE = True


class _FileLock:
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
        "custom_players": ["league", "Squadra", "Giocatore"],
        "players_stats": ["league", "Squadra", "Giocatore"],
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

    if _use_postgres():
        with _THREAD_LOCK:
            conn = _pg_connect()
            try:
                if not _PG_INIT_DONE:
                    _pg_ensure_table(conn)
                with conn.cursor() as cur:
                    if clean_df.empty:
                        cur.execute("DELETE FROM app_tables WHERE table_name = %s", (table_name,))
                    else:
                        payload = clean_df.to_json(orient="split", date_format="iso")
                        cur.execute(
                            """
                            INSERT INTO app_tables (table_name, payload_json, updated_at)
                            VALUES (%s, %s, NOW())
                            ON CONFLICT (table_name) DO UPDATE
                            SET payload_json = EXCLUDED.payload_json, updated_at = NOW()
                            """,
                            (table_name, payload),
                        )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        return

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

    if _use_postgres():
        with _THREAD_LOCK:
            conn = _pg_connect()
            try:
                if not _PG_INIT_DONE:
                    _pg_ensure_table(conn)
                with conn.cursor() as cur:
                    cur.execute("SELECT payload_json FROM app_tables WHERE table_name = %s", (table_name,))
                    row = cur.fetchone()
            finally:
                conn.close()
        if not row or row[0] is None:
            return pd.DataFrame()
        raw_payload = row[0]
        if isinstance(raw_payload, (dict, list)):
            raw_payload = json.dumps(raw_payload, ensure_ascii=False)
        raw_str = str(raw_payload).strip()
        if not raw_str:
            return pd.DataFrame()
        try:
            df = pd.read_json(io.StringIO(raw_str), orient="split")
        except ValueError:
            return pd.DataFrame()
        return _dedupe_columns_keep_last(df)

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
    if _use_postgres():
        return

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
