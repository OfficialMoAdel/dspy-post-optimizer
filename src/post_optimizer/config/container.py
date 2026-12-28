"""
Composition Root (`AppContainer`) wiring SQLite repositories, filesystem stores,
external clients, and LM factory helpers in one top-level module (zero Streamlit).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import dspy

from post_optimizer.clients.openrouter_client import (
    check_openrouter_reachability,
    fetch_openrouter_catalog,
)
from post_optimizer.db import Database
from post_optimizer.lm_factory import (
    create_evaluator_lm,
    create_isolated_lm,
    get_available_adapters,
    get_dspy_adapter,
)
from post_optimizer.migrations import ensure_migrated
from post_optimizer.models import ModelPricing
from post_optimizer.repositories.protocols import (
    ExportRepository,
    KnowledgeRepository,
    RunRepository,
    SettingsRubricRepository,
    VoiceProfileRepository,
    WorkspaceRepository,
)
from post_optimizer.repositories.register_pack_store import RegisterPackStore
from post_optimizer.repositories.voice_artifact_store import VoiceArtifactStore


@dataclass
class AppContainer:
    """Dependency injection container wiring all concrete persistence and client adapters."""

    db: Database
    workspaces: WorkspaceRepository
    knowledge: KnowledgeRepository
    runs: RunRepository
    settings_rubrics: SettingsRubricRepository
    voice_profiles: VoiceProfileRepository
    exporter: ExportRepository
    register_packs: RegisterPackStore
    voice_artifacts: VoiceArtifactStore
    create_lm: Callable[..., dspy.LM] = create_isolated_lm
    create_eval_lm: Callable[..., dspy.LM] = create_evaluator_lm
    get_adapter: Callable[[str], Any] = get_dspy_adapter
    get_adapters: Callable[[], Dict[str, str]] = get_available_adapters
    check_openrouter: Callable[..., Dict[str, Any]] = check_openrouter_reachability
    fetch_catalog: Callable[
        ..., Tuple[Dict[str, str], Dict[str, ModelPricing]]
    ] = fetch_openrouter_catalog

    def clear_register_pack_references(self, pack_id: str) -> int:
        """Atomically clear dangling register-pack references across workspaces and settings."""
        return self.db.clear_register_pack_references(pack_id)


def build_container(
    *,
    db_path: str,
    data_dir: Optional[Path] = None,
    auto_migrate: bool = False,
    custom_packs_dir: Optional[str] = None,
    compiled_profiles_dir: Optional[str] = None,
) -> AppContainer:
    """Build an explicit `AppContainer` wired to the provided SQLite path and artifact dirs."""
    if auto_migrate:
        ensure_migrated(
            db_path=db_path,
            data_dir=data_dir,
            profiles_dir=Path(compiled_profiles_dir) if compiled_profiles_dir else None,
        )
    db = Database(db_path=db_path)
    return AppContainer(
        db=db,
        workspaces=db.workspaces,
        knowledge=db.knowledge,
        runs=db.runs,
        settings_rubrics=db.settings_rubrics,
        voice_profiles=db.voice_profiles,
        exporter=db.exporter,
        register_packs=RegisterPackStore(custom_dir=custom_packs_dir),
        voice_artifacts=VoiceArtifactStore(base_dir=compiled_profiles_dir),
    )


def build_default_container() -> AppContainer:
    """
    Build the default `AppContainer` using the active DB context resolved by `utils._resolve_db_context()`
    so existing test monkeypatches on `utils.DB_FILE` / `utils.*_FILE`, `register_packs.REGISTER_PACKS_DIR`,
    and `gepa_trainer.COMPILED_PROFILES_DIR` remain 100% effective.
    """
    from post_optimizer import utils
    from post_optimizer.core import gepa_trainer, register_packs

    db_path, data_dir = utils.resolve_db_context()
    return build_container(
        db_path=db_path,
        data_dir=data_dir,
        auto_migrate=True,
        custom_packs_dir=register_packs.REGISTER_PACKS_DIR,
        compiled_profiles_dir=gepa_trainer.COMPILED_PROFILES_DIR,
    )
