"""
Pure Python SQLite (WAL mode) persistence facade (zero Streamlit dependency).
Delegates connection management and CRUD operations to specialized repositories under
`post_optimizer.repositories.sqlite` while preserving the full `Database` API and
test-spy hooks (`_connect`, `init_schema`, `_INITIALIZED_DB_SIGS`, `reset_initialized_db_cache`).
"""

import sqlite3
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

from post_optimizer.constants import DB_FILE, DEFAULT_WORKSPACE_ID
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
from post_optimizer.repositories.errors import StorageError  # noqa: F401
from post_optimizer.repositories.protocols import UnsetType
from post_optimizer.repositories.sqlite.connection import (
    _UNSET,
    INITIALIZED_DB_SIGS,
    SCHEMA_VERSION,
    SqliteConnectionManager,
    db_file_sig,
    now_str,
    reset_initialized_db_cache,
)
from post_optimizer.repositories.sqlite.export_repo import SqliteExportRepository
from post_optimizer.repositories.sqlite.knowledge_repo import SqliteKnowledgeRepository
from post_optimizer.repositories.sqlite.run_repo import (
    SqliteRunRepository,
    decode_output,
    encode_output,
)
from post_optimizer.repositories.sqlite.settings_rubric_repo import (
    SqliteSettingsRubricRepository,
)
from post_optimizer.repositories.sqlite.voice_profile_repo import (
    SqliteVoiceProfileRepository,
)
from post_optimizer.repositories.sqlite.workspace_repo import SqliteWorkspaceRepository
from post_optimizer.shared.settings import normalize_settings

# Backwards-compatible module-level aliases (same dict instance for schema memoization)
_INITIALIZED_DB_SIGS = INITIALIZED_DB_SIGS
_db_file_sig = db_file_sig
_now_str = now_str
_encode_output = encode_output
_decode_output = decode_output


def _normalize_settings_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    return normalize_settings(
        raw,
        ensure_workspace_id=True,
        valid_adapters=set(get_available_adapters().values()),
    )


class Database:
    """SQLite (WAL mode) persistence facade aggregating specialized repositories."""

    def __init__(self, db_path: str = DB_FILE, *, ensure_schema: bool = True):
        self.db_path = str(db_path)
        self._conn_mgr = SqliteConnectionManager(
            db_path=self.db_path,
            ensure_schema=False,
            connect_hook=lambda set_wal: self._connect(set_wal=set_wal),
            init_schema_hook=self.init_schema,
        )
        self.workspaces = SqliteWorkspaceRepository(tx=self.transaction)
        self.knowledge = SqliteKnowledgeRepository(tx=self.transaction)
        self.runs = SqliteRunRepository(
            tx=self.transaction,
            ensure_default_workspace=self._ensure_default_workspace_conn,
        )
        self.settings_rubrics = SqliteSettingsRubricRepository(
            tx=self.transaction,
            ensure_default_workspace=self._ensure_default_workspace_conn,
            valid_adapters_provider=lambda: set(get_available_adapters().values()),
        )
        self.voice_profiles = SqliteVoiceProfileRepository(
            tx=self.transaction,
            ensure_default_workspace=self._ensure_default_workspace_conn,
        )
        self.exporter = SqliteExportRepository(tx=self.transaction)

        if ensure_schema:
            self._conn_mgr.ensure_initialized()

    def _connect(self, *, set_wal: bool = False) -> sqlite3.Connection:
        return self._conn_mgr.default_connect(set_wal=set_wal)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._conn_mgr.transaction() as conn:
            yield conn

    def init_schema(self) -> None:
        self._conn_mgr.init_schema()

    def _ensure_default_workspace_conn(self, conn: sqlite3.Connection) -> None:
        self._conn_mgr.ensure_default_workspace_conn(conn)

    def get_journal_mode(self) -> str:
        return self._conn_mgr.get_journal_mode()

    def get_meta(self, key: str) -> Optional[str]:
        return self._conn_mgr.get_meta(key)

    def set_meta(self, key: str, value: str) -> None:
        self._conn_mgr.set_meta(key, value)

    # ------------------------------------------------------------------
    # Workspaces
    # ------------------------------------------------------------------

    def list_workspaces(self) -> List[Workspace]:
        return self.workspaces.list_workspaces()

    def get_workspace(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> Optional[Workspace]:
        return self.workspaces.get_workspace(workspace_id=workspace_id)

    def upsert_workspace(self, workspace: Workspace) -> Workspace:
        return self.workspaces.upsert_workspace(workspace)

    def delete_workspace(self, workspace_id: str) -> bool:
        return self.workspaces.delete_workspace(workspace_id)

    def clear_register_pack_references(self, pack_id: str) -> int:
        """Atomically clear dangling references to a deleted custom Register Pack across workspaces and app_settings."""
        clean_id = (pack_id or "").strip().lower()
        if not clean_id:
            return 0
        with self.transaction() as conn:
            ws_cleared = self.workspaces.clear_register_pack_links_conn(conn, clean_id)
            setting_cleared = self.settings_rubrics.clear_register_pack_setting_conn(
                conn, clean_id
            )
        return ws_cleared + setting_cleared

    # ------------------------------------------------------------------
    # Fact Vault & Preferred Glossary
    # ------------------------------------------------------------------

    def list_facts(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> List[FactVaultEntry]:
        return self.knowledge.list_facts(workspace_id=workspace_id)

    def upsert_fact(self, entry: FactVaultEntry) -> FactVaultEntry:
        return self.knowledge.upsert_fact(entry)

    def delete_fact(self, fact_id: int) -> bool:
        return self.knowledge.delete_fact(fact_id)

    def list_glossary(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> List[GlossaryEntry]:
        return self.knowledge.list_glossary(workspace_id=workspace_id)

    def upsert_glossary_entry(self, entry: GlossaryEntry) -> GlossaryEntry:
        return self.knowledge.upsert_glossary_entry(entry)

    def delete_glossary_entry(self, entry_id: int) -> bool:
        return self.knowledge.delete_glossary_entry(entry_id)

    # ------------------------------------------------------------------
    # Platform Rubrics & App Settings
    # ------------------------------------------------------------------

    def load_platform_rubrics(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> Dict[str, List[CategoryConfig]]:
        return self.settings_rubrics.load_platform_rubrics(workspace_id=workspace_id)

    def save_platform_rubrics(
        self,
        platform_categories: Dict[str, List[CategoryConfig]],
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> None:
        self.settings_rubrics.save_platform_rubrics(
            platform_categories, workspace_id=workspace_id
        )

    def load_settings(self) -> Dict[str, Any]:
        return self.settings_rubrics.load_settings()

    def save_settings(self, settings: Dict[str, Any]) -> None:
        self.settings_rubrics.save_settings(settings)

    # ------------------------------------------------------------------
    # Runs, Cascade Outputs & Input History
    # ------------------------------------------------------------------

    def _row_to_optimization_record(self, row: sqlite3.Row) -> OptimizationRecord:
        return self.runs.row_to_optimization_record(row)

    def _insert_run_conn(
        self,
        conn: sqlite3.Connection,
        record: OptimizationRecord,
        workspace_id: str,
    ) -> int:
        return self.runs._insert_run_conn(conn, record, workspace_id)

    def add_run(
        self,
        record: OptimizationRecord,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> int:
        return self.runs.add_run(record, workspace_id=workspace_id)

    def update_run_feedback(
        self,
        run_id: int,
        human_final_output: Union[str, List[str], None, UnsetType] = _UNSET,
        outcome_tag: Union[str, None, UnsetType] = _UNSET,
        *,
        clear_outcome_tag: bool = False,
    ) -> bool:
        return self.runs.update_run_feedback(
            run_id,
            human_final_output=human_final_output,
            outcome_tag=outcome_tag,
            clear_outcome_tag=clear_outcome_tag,
        )

    def list_runs(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        limit: Optional[int] = None,
    ) -> List[OptimizationRecord]:
        return self.runs.list_runs(workspace_id=workspace_id, limit=limit)

    def sync_runs(
        self,
        records: Sequence[OptimizationRecord],
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> List[OptimizationRecord]:
        return self.runs.sync_runs(records, workspace_id=workspace_id)

    def save_cascade_outputs(
        self, run_id: int, drafts: Sequence[CascadeDraft]
    ) -> List[CascadeOutputRecord]:
        return self.runs.save_cascade_outputs(run_id, drafts)

    def list_cascade_outputs(self, run_id: int) -> List[CascadeOutputRecord]:
        return self.runs.list_cascade_outputs(run_id)

    def load_input_history(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> List[str]:
        return self.runs.load_input_history(workspace_id=workspace_id)

    def save_input_history(
        self,
        history: Sequence[str],
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> None:
        self.runs.save_input_history(history, workspace_id=workspace_id)

    # ------------------------------------------------------------------
    # Voice Profiles
    # ------------------------------------------------------------------

    def upsert_voice_profile(self, profile: VoiceProfileRecord) -> VoiceProfileRecord:
        return self.voice_profiles.upsert_voice_profile(profile)

    def list_voice_profiles(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        platform_id: Optional[str] = None,
    ) -> List[VoiceProfileRecord]:
        return self.voice_profiles.list_voice_profiles(
            workspace_id=workspace_id, platform_id=platform_id
        )

    def delete_voice_profile(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        platform_id: str = "",
        strategy: Optional[str] = None,
    ) -> int:
        return self.voice_profiles.delete_voice_profile(
            workspace_id=workspace_id, platform_id=platform_id, strategy=strategy
        )

    # ------------------------------------------------------------------
    # Full Portable JSON Export
    # ------------------------------------------------------------------

    def export_all_to_dict(self) -> Dict[str, Any]:
        return self.exporter.export_all_to_dict()

    def export_all_to_json(self) -> str:
        return self.exporter.export_all_to_json()


__all__ = [
    "Database",
    "SCHEMA_VERSION",
    "StorageError",
    "_UNSET",
    "_INITIALIZED_DB_SIGS",
    "_db_file_sig",
    "_now_str",
    "_encode_output",
    "_decode_output",
    "_normalize_settings_dict",
    "reset_initialized_db_cache",
]
