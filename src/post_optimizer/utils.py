"""
Backwards-compatible pure Python facade (ZERO Streamlit imports).
Routes persistence through SQLite (WAL mode) with automatic one-time migration from legacy
`data/*.json` files, while keeping pure JSON helpers, LM factory, and OpenRouter pricing intact.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import dspy

from post_optimizer import constants
from post_optimizer.constants import (
    CATEGORIES_FILE,
    DB_FILE,
    DEFAULT_ADAPTER,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_MODEL,
    DEFAULT_USE_CACHE,
    DEFAULT_WORKSPACE_ID,
    GENERATOR_BASE_TEMPERATURE,
    HISTORY_FILE,
    OPTIMIZATION_HISTORY_FILE,
    PLATFORM_CATEGORIES_FILE,
    SETTINGS_FILE,
    THREAD_CATEGORIES_FILE,
)
from post_optimizer.db import _UNSET, Database
from post_optimizer.helpers import (
    format_fact_vault_for_prompt,
    is_valid_tweet,
    tweet_effective_length,
)
from post_optimizer.lm_factory import (
    configure_dspy_cache,
    create_evaluator_lm,
    create_isolated_lm,
    get_available_adapters,
    get_dspy_adapter,
    get_openrouter_api_key,
)
from post_optimizer.migrations import ensure_migrated
from post_optimizer.models import (
    CascadeDraft,
    CascadeOutputRecord,
    CategoryConfig,
    FactVaultEntry,
    GlossaryEntry,
    MigrationReport,
    OptimizationRecord,
    VoiceProfileRecord,
    Workspace,
)
from post_optimizer.openrouter import (
    estimate_usage_cost,
    fetch_openrouter_catalog,
    fetch_openrouter_models,
)
from post_optimizer.platforms import get_platform_profile
from post_optimizer.repositories.errors import StorageError
from post_optimizer.repositories.fs import atomic_write_json
from post_optimizer.repositories.protocols import UnsetType
from post_optimizer.shared.settings import get_default_settings
from post_optimizer.shared.text import is_free_model_id
from post_optimizer.storage import (
    add_optimization_record,
    add_to_input_history,
)

if TYPE_CHECKING:
    from post_optimizer.config.container import AppContainer

# Backwards-compatible alias for tests/callers
_atomic_write_json = atomic_write_json


def resolve_db_context() -> Tuple[str, Path]:
    """
    Resolve active SQLite DB path and corresponding data directory.
    If tests monkeypatch `utils.DB_FILE` or any legacy `utils.*_FILE` path into a temp directory,
    automatically isolate SQLite into that directory so tests never touch production `data/`.
    """
    if DB_FILE != constants.DB_FILE:
        db_p = Path(DB_FILE)
        return str(db_p), db_p.parent

    for current_val, default_val in (
        (SETTINGS_FILE, constants.SETTINGS_FILE),
        (PLATFORM_CATEGORIES_FILE, constants.PLATFORM_CATEGORIES_FILE),
        (OPTIMIZATION_HISTORY_FILE, constants.OPTIMIZATION_HISTORY_FILE),
        (HISTORY_FILE, constants.HISTORY_FILE),
    ):
        if current_val != default_val:
            data_dir = Path(current_val).parent
            return str(data_dir / "post_optimizer.db"), data_dir

    return constants.DB_FILE, Path(constants.DATA_DIR)


_resolve_db_context = resolve_db_context


def ensure_database_migrated() -> MigrationReport:
    """Run idempotent one-time backup + JSON -> SQLite migration for the active DB context."""
    db_path, data_dir = resolve_db_context()
    return ensure_migrated(db_path=db_path, data_dir=data_dir)


def get_database() -> Database:
    """Return the active SQLite WAL Database instance (auto-migrating legacy JSON once)."""
    db_path, data_dir = resolve_db_context()
    ensure_migrated(db_path=db_path, data_dir=data_dir)
    return Database(db_path=db_path)


def get_container() -> "AppContainer":
    """Return the active `AppContainer` Composition Root for the resolved DB context."""
    from post_optimizer.config.container import build_default_container

    return build_default_container()


def get_dspy_lm(
    model_name: str,
    temperature: float = GENERATOR_BASE_TEMPERATURE,
    use_cache: bool = DEFAULT_USE_CACHE,
    rollout_id: Optional[int] = None,
) -> dspy.LM:
    return create_isolated_lm(
        model_name=model_name,
        temperature=temperature,
        use_cache=use_cache,
        rollout_id=rollout_id,
    )


def get_evaluator_lm(
    model_name: str = DEFAULT_EVALUATOR_MODEL,
    use_cache: bool = DEFAULT_USE_CACHE,
) -> dspy.LM:
    return create_evaluator_lm(model_name=model_name, use_cache=use_cache)


def initialize_dspy(
    model_name: str = DEFAULT_MODEL,
    use_cache: bool = DEFAULT_USE_CACHE,
    adapter_key: str = DEFAULT_ADAPTER,
) -> bool:
    """
    Validate API key availability and configure DSPy cache without mutating
    thread-bound global dspy.settings (all calls use explicit dspy.context).
    """
    _ = model_name, adapter_key
    get_openrouter_api_key()
    configure_dspy_cache(use_cache=use_cache)
    return True


def load_all_platform_categories(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> Dict[str, List[CategoryConfig]]:
    return get_database().load_platform_rubrics(workspace_id=workspace_id)


def save_all_platform_categories(
    platform_categories: Dict[str, List[CategoryConfig]],
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> None:
    get_database().save_platform_rubrics(platform_categories, workspace_id=workspace_id)


def save_settings(settings: Dict[str, Any]) -> None:
    get_database().save_settings(settings)


def load_settings() -> Dict[str, Any]:
    return get_database().load_settings()


def save_input_history(
    history: List[str],
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> None:
    get_database().save_input_history(history, workspace_id=workspace_id)


def load_input_history(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> List[str]:
    return get_database().load_input_history(workspace_id=workspace_id)


def load_optimization_history(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> List[OptimizationRecord]:
    return get_database().list_runs(workspace_id=workspace_id)


def save_optimization_history(
    records: List[OptimizationRecord],
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> List[OptimizationRecord]:
    return get_database().sync_runs(records, workspace_id=workspace_id)


def save_cascade_outputs_for_run(
    run_id: int,
    drafts: Sequence[CascadeDraft],
) -> List[CascadeOutputRecord]:
    return get_database().save_cascade_outputs(run_id=run_id, drafts=drafts)


def list_workspaces() -> List[Workspace]:
    return get_database().list_workspaces()


def get_workspace(workspace_id: str = DEFAULT_WORKSPACE_ID) -> Optional[Workspace]:
    return get_database().get_workspace(workspace_id=workspace_id)


def upsert_workspace(workspace: Workspace) -> Workspace:
    return get_database().upsert_workspace(workspace)


def delete_workspace(workspace_id: str) -> bool:
    return get_database().delete_workspace(workspace_id)


def clear_register_pack_references(pack_id: str) -> int:
    return get_database().clear_register_pack_references(pack_id)


def list_facts(workspace_id: str = DEFAULT_WORKSPACE_ID) -> List[FactVaultEntry]:
    return get_database().list_facts(workspace_id=workspace_id)


def upsert_fact(entry: FactVaultEntry) -> FactVaultEntry:
    return get_database().upsert_fact(entry)


def delete_fact(fact_id: int) -> bool:
    return get_database().delete_fact(fact_id)


def list_glossary(workspace_id: str = DEFAULT_WORKSPACE_ID) -> List[GlossaryEntry]:
    return get_database().list_glossary(workspace_id=workspace_id)


def upsert_glossary_entry(entry: GlossaryEntry) -> GlossaryEntry:
    return get_database().upsert_glossary_entry(entry)


def delete_glossary_entry(entry_id: int) -> bool:
    return get_database().delete_glossary_entry(entry_id)


def get_fact_vault_context(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> Tuple[str, List[str]]:
    """Return (formatted_grounding_prompt, banned_phrases) for the active workspace."""
    facts = list_facts(workspace_id=workspace_id)
    return format_fact_vault_for_prompt(facts)


def upsert_voice_profile_record(profile: VoiceProfileRecord) -> VoiceProfileRecord:
    return get_database().upsert_voice_profile(profile)


def list_voice_profile_records(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    platform_id: Optional[str] = None,
) -> List[VoiceProfileRecord]:
    return get_database().list_voice_profiles(
        workspace_id=workspace_id, platform_id=platform_id
    )


def delete_voice_profile_records(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    platform_id: str = "",
    strategy: Optional[str] = None,
) -> int:
    return get_database().delete_voice_profile(
        workspace_id=workspace_id,
        platform_id=platform_id,
        strategy=strategy,
    )


def update_run_feedback(
    run_id: int,
    human_final_output: Union[str, List[str], None, UnsetType] = _UNSET,
    outcome_tag: Union[str, None, UnsetType] = _UNSET,
    *,
    clear_outcome_tag: bool = False,
) -> bool:
    return get_database().update_run_feedback(
        run_id=run_id,
        human_final_output=human_final_output,
        outcome_tag=outcome_tag,
        clear_outcome_tag=clear_outcome_tag,
    )


def export_database_json() -> str:
    """Export all SQLite tables as a portable JSON string for backup/download."""
    return get_database().export_all_to_json()


__all__ = [
    "DB_FILE",
    "CATEGORIES_FILE",
    "THREAD_CATEGORIES_FILE",
    "PLATFORM_CATEGORIES_FILE",
    "SETTINGS_FILE",
    "HISTORY_FILE",
    "OPTIMIZATION_HISTORY_FILE",
    "Database",
    "StorageError",
    "atomic_write_json",
    "ensure_database_migrated",
    "resolve_db_context",
    "get_container",
    "get_database",
    "export_database_json",
    "save_cascade_outputs_for_run",
    "list_workspaces",
    "get_workspace",
    "upsert_workspace",
    "delete_workspace",
    "clear_register_pack_references",
    "list_facts",
    "upsert_fact",
    "delete_fact",
    "list_glossary",
    "upsert_glossary_entry",
    "delete_glossary_entry",
    "get_fact_vault_context",
    "upsert_voice_profile_record",
    "list_voice_profile_records",
    "delete_voice_profile_records",
    "update_run_feedback",
    "estimate_usage_cost",
    "get_available_adapters",
    "is_free_model_id",
    "get_dspy_adapter",
    "fetch_openrouter_catalog",
    "fetch_openrouter_models",
    "get_dspy_lm",
    "get_evaluator_lm",
    "initialize_dspy",
    "load_all_platform_categories",
    "save_all_platform_categories",
    "save_settings",
    "load_settings",
    "get_default_settings",
    "save_input_history",
    "load_input_history",
    "add_to_input_history",
    "load_optimization_history",
    "save_optimization_history",
    "add_optimization_record",
    "is_valid_tweet",
    "tweet_effective_length",
    "get_platform_profile",
]
