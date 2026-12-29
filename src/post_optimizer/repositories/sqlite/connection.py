"""SQLite connection management, WAL initialization, schema_meta, and shared cache."""

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

from post_optimizer.constants import (
    DB_FILE,
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_PERSONA_ID,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_WORKSPACE_ID,
    DEFAULT_WORKSPACE_NAME,
)
from post_optimizer.repositories.errors import StorageError
from post_optimizer.repositories.protocols import UNSET

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "3"
_UNSET: Any = UNSET
INITIALIZED_DB_SIGS: Dict[str, Tuple[int, int, int]] = {}


def db_file_sig(path_str: str) -> Optional[Tuple[int, int, int]]:
    try:
        st = Path(path_str).stat()
        return (st.st_dev, st.st_ino, st.st_ctime_ns)
    except OSError:
        return None


def reset_initialized_db_cache(db_path: Optional[str] = None) -> None:
    """Clear in-memory schema initialization cache (useful for tests or external DB resets)."""
    if db_path is None:
        INITIALIZED_DB_SIGS.clear()
    else:
        resolved = str(Path(db_path).resolve())
        INITIALIZED_DB_SIGS.pop(resolved, None)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    active_platforms_json TEXT NOT NULL,
    default_persona TEXT NOT NULL,
    default_dialect TEXT NOT NULL,
    default_register_pack TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fact_vault (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    banned_phrases_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS glossary_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    variants_json TEXT NOT NULL DEFAULT '[]',
    kind TEXT NOT NULL DEFAULT 'prefer_arabic',
    priority INTEGER NOT NULL DEFAULT 70,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS platform_rubrics (
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    platform_id TEXT NOT NULL,
    categories_json TEXT NOT NULL,
    PRIMARY KEY (workspace_id, platform_id)
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    platform_id TEXT NOT NULL,
    input_text TEXT NOT NULL,
    ai_best_output TEXT NOT NULL,
    human_final_output TEXT,
    outcome_tag TEXT,
    tokens_json TEXT NOT NULL DEFAULT '{}',
    cost_usd REAL NOT NULL DEFAULT 0.0,
    models_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cascade_outputs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    target_platform_id TEXT NOT NULL,
    content_json TEXT NOT NULL,
    visual_idea TEXT NOT NULL DEFAULT '',
    error_text TEXT
);

CREATE TABLE IF NOT EXISTS voice_profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    platform_id TEXT NOT NULL,
    dialect TEXT NOT NULL DEFAULT 'professional_modern',
    strategy TEXT NOT NULL DEFAULT 'gepa',
    artifact_path TEXT NOT NULL,
    val_metrics_json TEXT NOT NULL DEFAULT '{}',
    trained_on_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    UNIQUE(workspace_id, platform_id, dialect, strategy)
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS input_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

DROP INDEX IF EXISTS idx_runs_workspace_created;
DROP INDEX IF EXISTS idx_fact_vault_workspace;
DROP INDEX IF EXISTS idx_glossary_workspace;
DROP INDEX IF EXISTS idx_cascade_outputs_run;
DROP INDEX IF EXISTS idx_voice_profiles_lookup;
DROP INDEX IF EXISTS idx_input_history_workspace;

CREATE INDEX IF NOT EXISTS idx_fact_vault_ws ON fact_vault(workspace_id, id);
CREATE INDEX IF NOT EXISTS idx_glossary_ws ON glossary_entries(workspace_id, priority DESC, source);
CREATE INDEX IF NOT EXISTS idx_runs_ws_id ON runs(workspace_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_cascade_run ON cascade_outputs(run_id, id);
CREATE INDEX IF NOT EXISTS idx_voice_ws_plat ON voice_profiles(workspace_id, platform_id);
CREATE INDEX IF NOT EXISTS idx_input_history_ws ON input_history(workspace_id, id);
"""


class SqliteConnectionManager:
    """Manages SQLite connections, WAL pragma, schema initialization, and `schema_meta`."""

    def __init__(
        self,
        db_path: str = DB_FILE,
        *,
        ensure_schema: bool = True,
        connect_hook: Optional[Callable[[bool], sqlite3.Connection]] = None,
        init_schema_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        self.db_path = str(db_path)
        self._connect_hook = connect_hook
        self._init_schema_hook = init_schema_hook
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        if ensure_schema:
            self.ensure_initialized()

    def default_connect(self, *, set_wal: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA synchronous = NORMAL")
        if set_wal:
            conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def connect(self, *, set_wal: bool = False) -> sqlite3.Connection:
        if self._connect_hook is not None:
            return self._connect_hook(set_wal)
        return self.default_connect(set_wal=set_wal)

    def ensure_initialized(self) -> None:
        """Idempotently initialize SQLite schema once per observed DB file signature."""
        resolved_key = str(Path(self.db_path).resolve())
        current_sig = db_file_sig(self.db_path)
        if current_sig is not None and INITIALIZED_DB_SIGS.get(resolved_key) == current_sig:
            return
        if self._init_schema_hook is not None:
            self._init_schema_hook()
        else:
            self.init_schema()
        after_sig = db_file_sig(self.db_path)
        if after_sig is not None:
            INITIALIZED_DB_SIGS[resolved_key] = after_sig

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect(set_wal=False)
        try:
            yield conn
            conn.commit()
        except Exception as exc:
            try:
                conn.rollback()
            except Exception as rb_exc:
                logger.warning("SQLite rollback failed: %s", rb_exc)
            if not isinstance(exc, sqlite3.Error):
                raise
            raise StorageError(
                f"SQLite transaction failed ({self.db_path}): {exc}"
            ) from exc
        finally:
            conn.close()

    def init_schema(self) -> None:
        # Fast read-only probe so WAL checkpoint ctime_ns bumps never take write locks on steady-state DBs
        probe_conn = self.connect(set_wal=False)
        try:
            ver_row = probe_conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            ws_row = probe_conn.execute(
                "SELECT 1 FROM workspaces WHERE id = ?", (DEFAULT_WORKSPACE_ID,)
            ).fetchone()
            mode_row = probe_conn.execute("PRAGMA journal_mode").fetchone()
            legacy_idx = probe_conn.execute(
                """
                SELECT 1 FROM sqlite_master
                WHERE type = 'index' AND name IN (
                    'idx_runs_workspace_created',
                    'idx_fact_vault_workspace',
                    'idx_glossary_workspace',
                    'idx_cascade_outputs_run',
                    'idx_voice_profiles_lookup',
                    'idx_input_history_workspace'
                )
                LIMIT 1
                """
            ).fetchone()
            if (
                ver_row is not None
                and str(ver_row["value"]) == SCHEMA_VERSION
                and ws_row is not None
                and mode_row is not None
                and str(mode_row[0]).lower() == "wal"
                and legacy_idx is None
            ):
                sig = db_file_sig(self.db_path)
                if sig is not None:
                    INITIALIZED_DB_SIGS[str(Path(self.db_path).resolve())] = sig
                return
        except sqlite3.OperationalError:
            pass
        finally:
            probe_conn.close()

        conn = self.connect(set_wal=True)
        try:
            conn.executescript(_SCHEMA_SQL)
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(workspaces)").fetchall()
            }
            if "default_register_pack" not in cols:
                conn.execute(
                    "ALTER TABLE workspaces ADD COLUMN default_register_pack TEXT NOT NULL DEFAULT ''"
                )
            conn.execute(
                """
                INSERT INTO schema_meta (key, value) VALUES ('schema_version', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (SCHEMA_VERSION,),
            )
            self.ensure_default_workspace_conn(conn)
            conn.commit()
        except Exception as exc:
            try:
                conn.rollback()
            except Exception as rb_exc:
                logger.warning("SQLite schema init rollback failed: %s", rb_exc)
            if isinstance(exc, StorageError):
                raise
            raise StorageError(
                f"SQLite schema initialization failed ({self.db_path}): {exc}"
            ) from exc
        finally:
            conn.close()
        sig = db_file_sig(self.db_path)
        if sig is not None:
            INITIALIZED_DB_SIGS[str(Path(self.db_path).resolve())] = sig

    @staticmethod
    def ensure_default_workspace_conn(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO workspaces (
                id, name, active_platforms_json, default_persona,
                default_dialect, default_register_pack, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                DEFAULT_WORKSPACE_ID,
                DEFAULT_WORKSPACE_NAME,
                json.dumps(list(DEFAULT_ACTIVE_PLATFORMS), ensure_ascii=False),
                DEFAULT_PERSONA_ID,
                DEFAULT_ARABIC_DIALECT,
                DEFAULT_REGISTER_PACK_ID,
                now_str(),
            ),
        )

    def get_journal_mode(self) -> str:
        with self.transaction() as conn:
            row = conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else ""

    def get_meta(self, key: str) -> Optional[str]:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT value FROM schema_meta WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO schema_meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )
