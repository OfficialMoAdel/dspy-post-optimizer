"""
Pure Python SQLite (WAL mode) persistence layer (zero Streamlit dependency).
Implements all Phase 2 relational tables:
- workspaces
- fact_vault
- platform_rubrics
- runs
- cascade_outputs
- voice_profiles
Plus app_settings, input_history, and schema_meta for idempotent one-time migration.
"""

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from post_optimizer.constants import (
    DB_FILE,
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_ADAPTER,
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_OPTIMIZATION_STRATEGY,
    DEFAULT_PERSONA_ID,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_STUDIO_MODE,
    DEFAULT_VOICE_STRATEGY,
    DEFAULT_WARMTH_LEVEL,
    DEFAULT_WORKSPACE_ID,
    DEFAULT_WORKSPACE_NAME,
    MAX_HISTORY_ITEMS,
    MAX_OPTIMIZATION_HISTORY_ITEMS,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.helpers import normalize_categories
from post_optimizer.lm_factory import get_available_adapters
from post_optimizer.models import (
    CascadeDraft,
    CascadeOutputRecord,
    CategoryConfig,
    FactVaultEntry,
    GlossaryEntry,
    OptimizationRecord,
    VoiceProfileRecord,
    Workspace,
)
from post_optimizer.openrouter import is_free_model_id
from post_optimizer.platforms import ARABIC_DIALECT_PRESETS, PLATFORM_PROFILES
from post_optimizer.storage import StorageError, get_default_settings

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "3"
_UNSET: Any = object()
_INITIALIZED_DB_SIGS: Dict[str, Tuple[int, int, int]] = {}


def _db_file_sig(path_str: str) -> Optional[Tuple[int, int, int]]:
    try:
        st = Path(path_str).stat()
        return (st.st_dev, st.st_ino, st.st_ctime_ns)
    except OSError:
        return None


def reset_initialized_db_cache(db_path: Optional[str] = None) -> None:
    """Clear in-memory schema initialization cache (useful for tests or external DB resets)."""
    if db_path is None:
        _INITIALIZED_DB_SIGS.clear()
    else:
        resolved = str(Path(db_path).resolve())
        _INITIALIZED_DB_SIGS.pop(resolved, None)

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

CREATE INDEX IF NOT EXISTS idx_runs_workspace_created
    ON runs (workspace_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_fact_vault_workspace
    ON fact_vault (workspace_id);
CREATE INDEX IF NOT EXISTS idx_glossary_workspace
    ON glossary_entries (workspace_id);
CREATE INDEX IF NOT EXISTS idx_cascade_outputs_run
    ON cascade_outputs (run_id);
CREATE INDEX IF NOT EXISTS idx_voice_profiles_lookup
    ON voice_profiles (workspace_id, platform_id);
CREATE INDEX IF NOT EXISTS idx_input_history_workspace
    ON input_history (workspace_id, id ASC);
"""


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _encode_output(value: Optional[Union[str, List[str]]]) -> Optional[str]:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)


def _decode_output(raw: Optional[str]) -> Optional[Union[str, List[str]]]:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, (str, list)):
            return parsed
    except Exception:
        pass
    return raw


def _normalize_settings_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    merged = get_default_settings()
    merged.update(raw)
    valid_active = [
        p for p in merged.get("active_platforms", []) if p in PLATFORM_PROFILES
    ]
    if not valid_active:
        valid_active = list(DEFAULT_ACTIVE_PLATFORMS)
    merged["active_platforms"] = valid_active
    if merged.get("platform_id") not in valid_active:
        merged["platform_id"] = valid_active[0]

    valid_adapters = set(get_available_adapters().values())
    if merged.get("adapter") not in valid_adapters:
        merged["adapter"] = DEFAULT_ADAPTER

    if merged.get("arabic_dialect") not in ARABIC_DIALECT_PRESETS:
        merged["arabic_dialect"] = DEFAULT_ARABIC_DIALECT

    if merged.get("warmth_level") not in ("", *WARMTH_LEVEL_ORDER):
        merged["warmth_level"] = DEFAULT_WARMTH_LEVEL

    if merged.get("studio_mode") not in ("creator", "lab"):
        merged["studio_mode"] = DEFAULT_STUDIO_MODE

    if merged.get("optimization_strategy") not in ("pairwise", "hill_climbing"):
        merged["optimization_strategy"] = DEFAULT_OPTIMIZATION_STRATEGY

    if merged.get("voice_strategy") not in (
        "dynamic_few_shot",
        "gepa",
        "hybrid",
    ):
        merged["voice_strategy"] = DEFAULT_VOICE_STRATEGY

    has_paid_model = not is_free_model_id(
        str(merged.get("selected_model", ""))
    ) or not is_free_model_id(str(merged.get("evaluator_model", "")))
    if has_paid_model:
        merged["free_models_only"] = False

    if not merged.get("active_workspace_id"):
        merged["active_workspace_id"] = DEFAULT_WORKSPACE_ID

    return merged


class Database:
    """SQLite (WAL mode) persistence manager for Content Studio v10."""

    def __init__(self, db_path: str = DB_FILE, *, ensure_schema: bool = True):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        if ensure_schema:
            resolved = str(Path(self.db_path).resolve())
            sig = _db_file_sig(self.db_path)
            if sig is None or _INITIALIZED_DB_SIGS.get(resolved) != sig:
                self.init_schema()

    def _connect(self, *, set_wal: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        if set_wal:
            conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect(set_wal=False)
        try:
            yield conn
            conn.commit()
        except Exception as exc:
            conn.rollback()
            raise StorageError(f"SQLite transaction failed ({self.db_path}): {exc}") from exc
        finally:
            conn.close()

    def init_schema(self) -> None:
        conn = self._connect(set_wal=True)
        try:
            # Execute DDL outside a managed transaction because executescript() issues an implicit COMMIT.
            conn.executescript(_SCHEMA_SQL)
            # Backwards-compatible online migration for existing v2 SQLite DBs
            ws_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(workspaces);").fetchall()
            }
            if "default_register_pack" not in ws_cols:
                conn.execute(
                    "ALTER TABLE workspaces ADD COLUMN default_register_pack TEXT NOT NULL DEFAULT '';"
                )
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
                ("schema_version", SCHEMA_VERSION),
            )
            self._ensure_default_workspace_conn(conn)
            conn.commit()
        except Exception as exc:
            conn.rollback()
            raise StorageError(f"SQLite schema initialization failed ({self.db_path}): {exc}") from exc
        finally:
            conn.close()

        sig = _db_file_sig(self.db_path)
        if sig is not None:
            _INITIALIZED_DB_SIGS[str(Path(self.db_path).resolve())] = sig

    def _ensure_default_workspace_conn(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO workspaces
                (id, name, active_platforms_json, default_persona, default_dialect, default_register_pack, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                DEFAULT_WORKSPACE_ID,
                DEFAULT_WORKSPACE_NAME,
                json.dumps(list(DEFAULT_ACTIVE_PLATFORMS), ensure_ascii=False),
                DEFAULT_PERSONA_ID,
                DEFAULT_ARABIC_DIALECT,
                DEFAULT_REGISTER_PACK_ID,
                _now_str(),
            ),
        )

    def get_journal_mode(self) -> str:
        with self.transaction() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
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
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
                (key, value),
            )

    # ------------------------------------------------------------------
    # Workspaces
    # ------------------------------------------------------------------

    def list_workspaces(self) -> List[Workspace]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM workspaces ORDER BY CASE WHEN id = ? THEN 0 ELSE 1 END, created_at ASC",
                (DEFAULT_WORKSPACE_ID,),
            ).fetchall()
        return [
            Workspace(
                id=row["id"],
                name=row["name"],
                active_platforms=json.loads(row["active_platforms_json"]),
                default_persona=row["default_persona"],
                default_dialect=row["default_dialect"],
                default_register_pack=str(row["default_register_pack"] or ""),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def get_workspace(self, workspace_id: str = DEFAULT_WORKSPACE_ID) -> Optional[Workspace]:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE id = ?", (workspace_id,)
            ).fetchone()
        if not row:
            return None
        return Workspace(
            id=row["id"],
            name=row["name"],
            active_platforms=json.loads(row["active_platforms_json"]),
            default_persona=row["default_persona"],
            default_dialect=row["default_dialect"],
            default_register_pack=str(row["default_register_pack"] or ""),
            created_at=row["created_at"],
        )

    def upsert_workspace(self, workspace: Workspace) -> Workspace:
        created_at = workspace.created_at or _now_str()
        active_platforms = workspace.active_platforms or list(DEFAULT_ACTIVE_PLATFORMS)
        pack_id = (workspace.default_register_pack or "").strip()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO workspaces
                    (id, name, active_platforms_json, default_persona, default_dialect, default_register_pack, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    active_platforms_json = excluded.active_platforms_json,
                    default_persona = excluded.default_persona,
                    default_dialect = excluded.default_dialect,
                    default_register_pack = excluded.default_register_pack
                """,
                (
                    workspace.id,
                    workspace.name,
                    json.dumps(active_platforms, ensure_ascii=False),
                    workspace.default_persona,
                    workspace.default_dialect,
                    pack_id,
                    created_at,
                ),
            )
        return workspace.model_copy(
            update={
                "active_platforms": active_platforms,
                "default_register_pack": pack_id,
                "created_at": created_at,
            }
        )

    def delete_workspace(self, workspace_id: str) -> bool:
        if workspace_id == DEFAULT_WORKSPACE_ID:
            raise StorageError("Cannot delete the default workspace.")
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))
            return cur.rowcount > 0

    def clear_register_pack_references(self, pack_id: str) -> int:
        """Clear dangling `default_register_pack` workspace links and `register_pack_id` setting for a deleted pack."""
        clean_id = (pack_id or "").strip()
        if not clean_id:
            return 0
        now = _now_str()
        cleared = 0
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE workspaces SET default_register_pack = '' WHERE default_register_pack = ?",
                (clean_id,),
            )
            cleared += int(cur.rowcount or 0)
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = 'register_pack_id'"
            ).fetchone()
            if row is not None:
                try:
                    current_val = json.loads(row["value_json"])
                except Exception:
                    current_val = None
                if str(current_val or "").strip() == clean_id:
                    conn.execute(
                        "UPDATE app_settings SET value_json = ?, updated_at = ? WHERE key = 'register_pack_id'",
                        (json.dumps("", ensure_ascii=False), now),
                    )
                    cleared += 1
        return cleared

    # ------------------------------------------------------------------
    # Fact Vault
    # ------------------------------------------------------------------

    def list_facts(self, workspace_id: str = DEFAULT_WORKSPACE_ID) -> List[FactVaultEntry]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM fact_vault WHERE workspace_id = ? ORDER BY id ASC",
                (workspace_id,),
            ).fetchall()
        return [
            FactVaultEntry(
                id=int(row["id"]),
                workspace_id=row["workspace_id"],
                category=row["category"],
                content=row["content"],
                banned_phrases=json.loads(row["banned_phrases_json"] or "[]"),
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def upsert_fact(self, entry: FactVaultEntry) -> FactVaultEntry:
        now = _now_str()
        banned_json = json.dumps(entry.banned_phrases, ensure_ascii=False)
        with self.transaction() as conn:
            if entry.id is not None:
                cur = conn.execute(
                    """
                    UPDATE fact_vault
                    SET category = ?, content = ?, banned_phrases_json = ?, updated_at = ?
                    WHERE id = ? AND workspace_id = ?
                    """,
                    (
                        entry.category,
                        entry.content,
                        banned_json,
                        now,
                        entry.id,
                        entry.workspace_id,
                    ),
                )
                if cur.rowcount == 0:
                    raise StorageError(
                        f"Fact #{entry.id} not found in workspace '{entry.workspace_id}'."
                    )
                fact_id = entry.id
            else:
                cur = conn.execute(
                    """
                    INSERT INTO fact_vault
                        (workspace_id, category, content, banned_phrases_json, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (entry.workspace_id, entry.category, entry.content, banned_json, now),
                )
                fact_id = int(cur.lastrowid or 0)
        return entry.model_copy(update={"id": fact_id, "updated_at": now})

    def delete_fact(self, fact_id: int) -> bool:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM fact_vault WHERE id = ?", (fact_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Preferred Glossary (Phase 4)
    # ------------------------------------------------------------------

    def list_glossary(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> List[GlossaryEntry]:
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM glossary_entries
                WHERE workspace_id = ?
                ORDER BY priority DESC, LOWER(source) ASC, id ASC
                """,
                (workspace_id,),
            ).fetchall()
        return [
            GlossaryEntry(
                id=int(row["id"]),
                workspace_id=row["workspace_id"],
                source=row["source"],
                target=row["target"],
                variants=json.loads(row["variants_json"] or "[]"),
                kind=row["kind"],
                priority=int(row["priority"] or 70),
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def upsert_glossary_entry(self, entry: GlossaryEntry) -> GlossaryEntry:
        now = _now_str()
        variants_json = json.dumps(list(entry.variants or []), ensure_ascii=False)
        with self.transaction() as conn:
            if entry.id is not None:
                cur = conn.execute(
                    """
                    UPDATE glossary_entries
                    SET source = ?, target = ?, variants_json = ?, kind = ?, priority = ?, updated_at = ?
                    WHERE id = ? AND workspace_id = ?
                    """,
                    (
                        entry.source.strip(),
                        entry.target.strip(),
                        variants_json,
                        entry.kind,
                        int(entry.priority),
                        now,
                        entry.id,
                        entry.workspace_id,
                    ),
                )
                if cur.rowcount == 0:
                    raise StorageError(
                        f"Glossary entry #{entry.id} not found in workspace '{entry.workspace_id}'."
                    )
                entry_id = entry.id
            else:
                cur = conn.execute(
                    """
                    INSERT INTO glossary_entries
                        (workspace_id, source, target, variants_json, kind, priority, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.workspace_id,
                        entry.source.strip(),
                        entry.target.strip(),
                        variants_json,
                        entry.kind,
                        int(entry.priority),
                        now,
                    ),
                )
                entry_id = int(cur.lastrowid or 0)
        return entry.model_copy(
            update={
                "id": entry_id,
                "source": entry.source.strip(),
                "target": entry.target.strip(),
                "updated_at": now,
            }
        )

    def delete_glossary_entry(self, entry_id: int) -> bool:
        with self.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM glossary_entries WHERE id = ?", (entry_id,)
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Platform Rubrics
    # ------------------------------------------------------------------

    def load_platform_rubrics(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> Dict[str, List[CategoryConfig]]:
        result: Dict[str, List[CategoryConfig]] = {
            pid: [CategoryConfig(**c.model_dump()) for c in prof.default_categories]
            for pid, prof in PLATFORM_PROFILES.items()
        }
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT platform_id, categories_json FROM platform_rubrics WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()
        for row in rows:
            pid = row["platform_id"]
            if pid in result:
                try:
                    raw = json.loads(row["categories_json"])
                    if isinstance(raw, list) and raw:
                        result[pid] = normalize_categories(raw)
                except Exception as exc:
                    logger.warning("Failed to parse rubric for %s: %s", pid, exc)
        return result

    def save_platform_rubrics(
        self,
        platform_categories: Dict[str, List[CategoryConfig]],
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> None:
        with self.transaction() as conn:
            self._ensure_default_workspace_conn(conn)
            for pid, cats in platform_categories.items():
                payload = [c.model_dump() for c in normalize_categories(cats)]
                conn.execute(
                    """
                    INSERT INTO platform_rubrics (workspace_id, platform_id, categories_json)
                    VALUES (?, ?, ?)
                    ON CONFLICT(workspace_id, platform_id) DO UPDATE SET
                        categories_json = excluded.categories_json
                    """,
                    (workspace_id, pid, json.dumps(payload, ensure_ascii=False)),
                )

    # ------------------------------------------------------------------
    # Runs (Optimization History)
    # ------------------------------------------------------------------

    def _row_to_optimization_record(self, row: sqlite3.Row) -> OptimizationRecord:
        tokens_meta = json.loads(row["tokens_json"] or "{}")
        models_meta = json.loads(row["models_json"] or "{}")
        ai_best = _decode_output(row["ai_best_output"])
        human_final = _decode_output(row["human_final_output"])
        pid = row["platform_id"] or "x_single"
        mode = models_meta.get(
            "mode", "thread" if pid in ("x_thread", "instagram_carousel") else "single"
        )
        return OptimizationRecord(
            id=int(row["id"]),
            workspace_id=row["workspace_id"],
            timestamp=row["created_at"],
            mode=str(mode),
            platform_id=pid,
            input_text=row["input_text"],
            best_output=ai_best if ai_best is not None else "",
            human_final_output=human_final,
            outcome_tag=row["outcome_tag"],
            best_score=float(models_meta.get("best_score", 0.0)),
            iterations_run=int(models_meta.get("iterations_run", 1)),
            generator_model=str(models_meta.get("generator_model", "")),
            evaluator_model=str(models_meta.get("evaluator_model", "")),
            categories=list(models_meta.get("categories", [])),
            total_tokens=int(tokens_meta.get("total_tokens", 0)),
            cost_usd=float(row["cost_usd"] or 0.0),
            adapter_used=str(models_meta.get("adapter_used", DEFAULT_ADAPTER)),
            used_compiled_voice=bool(models_meta.get("used_compiled_voice", False)),
        )

    def _insert_run_conn(
        self,
        conn: sqlite3.Connection,
        record: OptimizationRecord,
        workspace_id: str,
    ) -> int:
        tokens_json = json.dumps({"total_tokens": record.total_tokens}, ensure_ascii=False)
        models_json = json.dumps(
            {
                "mode": record.mode,
                "best_score": record.best_score,
                "iterations_run": record.iterations_run,
                "generator_model": record.generator_model,
                "evaluator_model": record.evaluator_model,
                "categories": record.categories,
                "adapter_used": record.adapter_used,
                "used_compiled_voice": record.used_compiled_voice,
            },
            ensure_ascii=False,
        )
        cur = conn.execute(
            """
            INSERT INTO runs (
                workspace_id, platform_id, input_text, ai_best_output,
                human_final_output, outcome_tag, tokens_json, cost_usd,
                models_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                workspace_id,
                record.platform_id,
                record.input_text,
                _encode_output(record.best_output) or '""',
                _encode_output(record.human_final_output),
                record.outcome_tag,
                tokens_json,
                float(record.cost_usd),
                models_json,
                record.timestamp or _now_str(),
            ),
        )
        return int(cur.lastrowid or 0)

    def add_run(
        self,
        record: OptimizationRecord,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> int:
        with self.transaction() as conn:
            self._ensure_default_workspace_conn(conn)
            return self._insert_run_conn(conn, record, workspace_id)

    def update_run_feedback(
        self,
        run_id: int,
        human_final_output: Any = _UNSET,
        outcome_tag: Any = _UNSET,
        *,
        clear_outcome_tag: bool = False,
    ) -> bool:
        set_clauses: List[str] = []
        params: List[Any] = []

        if human_final_output is not _UNSET:
            if human_final_output is not None:
                set_clauses.append("human_final_output = ?")
                params.append(_encode_output(human_final_output))
        if clear_outcome_tag:
            set_clauses.append("outcome_tag = NULL")
        elif outcome_tag is not _UNSET:
            set_clauses.append("outcome_tag = ?")
            params.append(outcome_tag)

        if not set_clauses:
            with self.transaction() as conn:
                row = conn.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone()
                return row is not None

        params.append(run_id)
        with self.transaction() as conn:
            cur = conn.execute(
                f"UPDATE runs SET {', '.join(set_clauses)} WHERE id = ?",
                params,
            )
            return cur.rowcount > 0

    def list_runs(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        limit: Optional[int] = None,
    ) -> List[OptimizationRecord]:
        sql = "SELECT * FROM runs WHERE workspace_id = ? ORDER BY id DESC"
        params: List[Any] = [workspace_id]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        with self.transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_optimization_record(r) for r in rows]

    def sync_runs(
        self,
        records: Sequence[OptimizationRecord],
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> List[OptimizationRecord]:
        """Upsert a list of OptimizationRecord items (used by legacy save_optimization_history)."""
        capped = list(records)[:MAX_OPTIMIZATION_HISTORY_ITEMS]
        updated: List[OptimizationRecord] = []
        with self.transaction() as conn:
            self._ensure_default_workspace_conn(conn)
            for rec in reversed(capped):
                if rec.id is not None:
                    tokens_json = json.dumps(
                        {"total_tokens": rec.total_tokens}, ensure_ascii=False
                    )
                    models_json = json.dumps(
                        {
                            "mode": rec.mode,
                            "best_score": rec.best_score,
                            "iterations_run": rec.iterations_run,
                            "generator_model": rec.generator_model,
                            "evaluator_model": rec.evaluator_model,
                            "categories": rec.categories,
                            "adapter_used": rec.adapter_used,
                            "used_compiled_voice": rec.used_compiled_voice,
                        },
                        ensure_ascii=False,
                    )
                    cur = conn.execute(
                        """
                        UPDATE runs SET
                            platform_id = ?, input_text = ?, ai_best_output = ?,
                            human_final_output = COALESCE(?, human_final_output),
                            outcome_tag = COALESCE(?, outcome_tag),
                            tokens_json = ?, cost_usd = ?, models_json = ?, created_at = ?
                        WHERE id = ? AND workspace_id = ?
                        """,
                        (
                            rec.platform_id,
                            rec.input_text,
                            _encode_output(rec.best_output) or '""',
                            _encode_output(rec.human_final_output),
                            rec.outcome_tag,
                            tokens_json,
                            float(rec.cost_usd),
                            models_json,
                            rec.timestamp or _now_str(),
                            rec.id,
                            workspace_id,
                        ),
                    )
                    if cur.rowcount == 0:
                        new_id = self._insert_run_conn(conn, rec, workspace_id)
                        updated.append(
                            rec.model_copy(
                                update={"id": new_id, "workspace_id": workspace_id}
                            )
                        )
                    else:
                        updated.append(rec.model_copy(update={"workspace_id": workspace_id}))
                else:
                    # Deduplicate by (timestamp, platform_id, input_text) when saving bulk list
                    existing = conn.execute(
                        """
                        SELECT id FROM runs
                        WHERE workspace_id = ? AND created_at = ? AND platform_id = ? AND input_text = ?
                        LIMIT 1
                        """,
                        (workspace_id, rec.timestamp, rec.platform_id, rec.input_text),
                    ).fetchone()
                    if existing:
                        existing_id = int(existing["id"])
                        tokens_json = json.dumps(
                            {"total_tokens": rec.total_tokens}, ensure_ascii=False
                        )
                        models_json = json.dumps(
                            {
                                "mode": rec.mode,
                                "best_score": rec.best_score,
                                "iterations_run": rec.iterations_run,
                                "generator_model": rec.generator_model,
                                "evaluator_model": rec.evaluator_model,
                                "categories": rec.categories,
                                "adapter_used": rec.adapter_used,
                                "used_compiled_voice": rec.used_compiled_voice,
                            },
                            ensure_ascii=False,
                        )
                        conn.execute(
                            """
                            UPDATE runs SET
                                ai_best_output = ?,
                                human_final_output = COALESCE(?, human_final_output),
                                outcome_tag = COALESCE(?, outcome_tag),
                                tokens_json = ?,
                                cost_usd = ?,
                                models_json = ?
                            WHERE id = ?
                            """,
                            (
                                _encode_output(rec.best_output) or '""',
                                _encode_output(rec.human_final_output),
                                rec.outcome_tag,
                                tokens_json,
                                float(rec.cost_usd),
                                models_json,
                                existing_id,
                            ),
                        )
                        updated.append(
                            rec.model_copy(
                                update={"id": existing_id, "workspace_id": workspace_id}
                            )
                        )
                    else:
                        new_id = self._insert_run_conn(conn, rec, workspace_id)
                        updated.append(
                            rec.model_copy(
                                update={"id": new_id, "workspace_id": workspace_id}
                            )
                        )
        updated.reverse()
        return updated

    # ------------------------------------------------------------------
    # Cascade Outputs
    # ------------------------------------------------------------------

    def save_cascade_outputs(
        self, run_id: int, drafts: Sequence[CascadeDraft]
    ) -> List[CascadeOutputRecord]:
        saved: List[CascadeOutputRecord] = []
        with self.transaction() as conn:
            conn.execute("DELETE FROM cascade_outputs WHERE run_id = ?", (run_id,))
            for d in drafts:
                cur = conn.execute(
                    """
                    INSERT INTO cascade_outputs
                        (run_id, target_platform_id, content_json, visual_idea, error_text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        d.platform_id,
                        json.dumps(d.content, ensure_ascii=False),
                        d.visual_suggestion or "",
                        d.error,
                    ),
                )
                saved.append(
                    CascadeOutputRecord(
                        id=int(cur.lastrowid or 0),
                        run_id=run_id,
                        target_platform_id=d.platform_id,
                        content=d.content,
                        visual_idea=d.visual_suggestion or "",
                        error_text=d.error,
                    )
                )
        return saved

    def list_cascade_outputs(self, run_id: int) -> List[CascadeOutputRecord]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM cascade_outputs WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
        return [
            CascadeOutputRecord(
                id=int(row["id"]),
                run_id=int(row["run_id"]),
                target_platform_id=row["target_platform_id"],
                content=_decode_output(row["content_json"]) or "",
                visual_idea=row["visual_idea"] or "",
                error_text=row["error_text"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Voice Profiles
    # ------------------------------------------------------------------

    def upsert_voice_profile(self, profile: VoiceProfileRecord) -> VoiceProfileRecord:
        now = profile.updated_at or _now_str()
        with self.transaction() as conn:
            self._ensure_default_workspace_conn(conn)
            conn.execute(
                """
                INSERT INTO voice_profiles (
                    workspace_id, platform_id, dialect, strategy,
                    artifact_path, val_metrics_json, trained_on_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(workspace_id, platform_id, dialect, strategy) DO UPDATE SET
                    artifact_path = excluded.artifact_path,
                    val_metrics_json = excluded.val_metrics_json,
                    trained_on_count = excluded.trained_on_count,
                    updated_at = excluded.updated_at
                """,
                (
                    profile.workspace_id,
                    profile.platform_id,
                    profile.dialect,
                    profile.strategy,
                    profile.artifact_path,
                    json.dumps(profile.val_metrics, ensure_ascii=False),
                    int(profile.trained_on_count),
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT id FROM voice_profiles
                WHERE workspace_id = ? AND platform_id = ? AND dialect = ? AND strategy = ?
                """,
                (
                    profile.workspace_id,
                    profile.platform_id,
                    profile.dialect,
                    profile.strategy,
                ),
            ).fetchone()
            pid = int(row["id"]) if row else None
        return profile.model_copy(update={"id": pid, "updated_at": now})

    def list_voice_profiles(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        platform_id: Optional[str] = None,
    ) -> List[VoiceProfileRecord]:
        with self.transaction() as conn:
            if platform_id:
                rows = conn.execute(
                    "SELECT * FROM voice_profiles WHERE workspace_id = ? AND platform_id = ? ORDER BY updated_at DESC",
                    (workspace_id, platform_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM voice_profiles WHERE workspace_id = ? ORDER BY updated_at DESC",
                    (workspace_id,),
                ).fetchall()
        return [
            VoiceProfileRecord(
                id=int(row["id"]),
                workspace_id=row["workspace_id"],
                platform_id=row["platform_id"],
                dialect=row["dialect"],
                strategy=row["strategy"],
                artifact_path=row["artifact_path"],
                val_metrics=json.loads(row["val_metrics_json"] or "{}"),
                trained_on_count=int(row["trained_on_count"] or 0),
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def delete_voice_profile(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        platform_id: str = "",
        strategy: Optional[str] = None,
    ) -> int:
        sql = "DELETE FROM voice_profiles WHERE workspace_id = ?"
        params: List[Any] = [workspace_id]
        if platform_id:
            sql += " AND platform_id = ?"
            params.append(platform_id)
        if strategy:
            sql += " AND strategy = ?"
            params.append(strategy)
        with self.transaction() as conn:
            cur = conn.execute(sql, params)
            return int(cur.rowcount or 0)

    # ------------------------------------------------------------------
    # App Settings & Input History
    # ------------------------------------------------------------------

    def load_settings(self) -> Dict[str, Any]:
        with self.transaction() as conn:
            rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
        if not rows:
            defaults = _normalize_settings_dict({})
            self.save_settings(defaults)
            return defaults
        raw: Dict[str, Any] = {}
        for row in rows:
            try:
                raw[row["key"]] = json.loads(row["value_json"])
            except Exception:
                continue
        return _normalize_settings_dict(raw)

    def save_settings(self, settings: Dict[str, Any]) -> None:
        now = _now_str()
        with self.transaction() as conn:
            for key, val in settings.items():
                conn.execute(
                    """
                    INSERT INTO app_settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (str(key), json.dumps(val, ensure_ascii=False), now),
                )

    def load_input_history(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> List[str]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT content FROM input_history WHERE workspace_id = ? ORDER BY id ASC",
                (workspace_id,),
            ).fetchall()
        return [str(row["content"]) for row in rows]

    def save_input_history(
        self,
        history: Sequence[str],
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> None:
        now = _now_str()
        items = [str(item) for item in list(history)[:MAX_HISTORY_ITEMS] if str(item).strip()]
        with self.transaction() as conn:
            self._ensure_default_workspace_conn(conn)
            conn.execute(
                "DELETE FROM input_history WHERE workspace_id = ?", (workspace_id,)
            )
            conn.executemany(
                "INSERT INTO input_history (workspace_id, content, created_at) VALUES (?, ?, ?)",
                [(workspace_id, content, now) for content in items],
            )

    # ------------------------------------------------------------------
    # Full Portable JSON Export
    # ------------------------------------------------------------------

    def export_all_to_dict(self) -> Dict[str, Any]:
        """Export the entire SQLite database as a clean portable JSON-serializable dict."""
        with self.transaction() as conn:
            workspaces = [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "active_platforms": json.loads(r["active_platforms_json"]),
                    "default_persona": r["default_persona"],
                    "default_dialect": r["default_dialect"],
                    "default_register_pack": str(r["default_register_pack"] or ""),
                    "created_at": r["created_at"],
                }
                for r in conn.execute("SELECT * FROM workspaces ORDER BY created_at ASC").fetchall()
            ]
            fact_vault = [
                {
                    "id": int(r["id"]),
                    "workspace_id": r["workspace_id"],
                    "category": r["category"],
                    "content": r["content"],
                    "banned_phrases": json.loads(r["banned_phrases_json"] or "[]"),
                    "updated_at": r["updated_at"],
                }
                for r in conn.execute("SELECT * FROM fact_vault ORDER BY id ASC").fetchall()
            ]
            glossary_entries = [
                {
                    "id": int(r["id"]),
                    "workspace_id": r["workspace_id"],
                    "source": r["source"],
                    "target": r["target"],
                    "variants": json.loads(r["variants_json"] or "[]"),
                    "kind": r["kind"],
                    "priority": int(r["priority"] or 70),
                    "updated_at": r["updated_at"],
                }
                for r in conn.execute("SELECT * FROM glossary_entries ORDER BY priority DESC, id ASC").fetchall()
            ]
            platform_rubrics = [
                {
                    "workspace_id": r["workspace_id"],
                    "platform_id": r["platform_id"],
                    "categories": json.loads(r["categories_json"]),
                }
                for r in conn.execute(
                    "SELECT * FROM platform_rubrics ORDER BY workspace_id, platform_id"
                ).fetchall()
            ]
            runs = [
                self._row_to_optimization_record(r).model_dump()
                for r in conn.execute("SELECT * FROM runs ORDER BY id DESC").fetchall()
            ]
            cascade_outputs = [
                {
                    "id": int(r["id"]),
                    "run_id": int(r["run_id"]),
                    "target_platform_id": r["target_platform_id"],
                    "content": _decode_output(r["content_json"]),
                    "visual_idea": r["visual_idea"],
                    "error_text": r["error_text"],
                }
                for r in conn.execute("SELECT * FROM cascade_outputs ORDER BY id ASC").fetchall()
            ]
            voice_profiles = [
                {
                    "id": int(r["id"]),
                    "workspace_id": r["workspace_id"],
                    "platform_id": r["platform_id"],
                    "dialect": r["dialect"],
                    "strategy": r["strategy"],
                    "artifact_path": r["artifact_path"],
                    "val_metrics": json.loads(r["val_metrics_json"] or "{}"),
                    "trained_on_count": int(r["trained_on_count"] or 0),
                    "updated_at": r["updated_at"],
                }
                for r in conn.execute("SELECT * FROM voice_profiles ORDER BY id ASC").fetchall()
            ]
            settings_rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
            settings = {r["key"]: json.loads(r["value_json"]) for r in settings_rows}
            input_history = [
                {
                    "workspace_id": r["workspace_id"],
                    "content": r["content"],
                    "created_at": r["created_at"],
                }
                for r in conn.execute("SELECT * FROM input_history ORDER BY id ASC").fetchall()
            ]

        return {
            "exported_at": _now_str(),
            "schema_version": SCHEMA_VERSION,
            "workspaces": workspaces,
            "fact_vault": fact_vault,
            "glossary_entries": glossary_entries,
            "platform_rubrics": platform_rubrics,
            "runs": runs,
            "cascade_outputs": cascade_outputs,
            "voice_profiles": voice_profiles,
            "settings": settings,
            "input_history": input_history,
        }

    def export_all_to_json(self) -> str:
        return json.dumps(self.export_all_to_dict(), indent=2, ensure_ascii=False)
