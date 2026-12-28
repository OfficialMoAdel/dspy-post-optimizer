"""Typed invariant-preserving state controller for workspace, platform, and brand knowledge."""

import copy
from typing import Dict, List, Optional

from post_optimizer.constants import (
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_PLATFORM_ID,
    DEFAULT_WARMTH_LEVEL,
)
from post_optimizer.models import (
    CategoryConfig,
    FactVaultEntry,
    GlossaryEntry,
    OptimizationRecord,
    Workspace,
)
from post_optimizer.ui.state.types import SessionStateLike


class WorkspaceStateController:
    """Manages workspace-scoped flat keys in Streamlit `session_state` while upholding invariants."""

    def __init__(self, state: SessionStateLike) -> None:
        self._state = state

    def switch_workspace(
        self,
        workspace: Workspace,
        *,
        platform_categories: Dict[str, List[CategoryConfig]],
        input_history: List[str],
        optimization_history: List[OptimizationRecord],
        fact_vault_entries: List[FactVaultEntry],
        glossary_entries: Optional[List[GlossaryEntry]] = None,
    ) -> None:
        """Swap isolated workspace state cleanly and keep `platform_id` within `active_platforms`."""
        active_plats = list(workspace.active_platforms or DEFAULT_ACTIVE_PLATFORMS)
        current_pid = self._state.get("platform_id", DEFAULT_PLATFORM_ID)
        next_pid = current_pid if current_pid in active_plats else active_plats[0]

        self._state["active_workspace_id"] = workspace.id
        self._state["active_platforms"] = active_plats
        self._state["platform_id"] = next_pid
        self._state["persona_id"] = workspace.default_persona
        self._state["arabic_dialect"] = workspace.default_dialect
        self._state["register_pack_id"] = workspace.default_register_pack
        self._state["warmth_level"] = DEFAULT_WARMTH_LEVEL
        self._state["warmth_register_dial_slider"] = DEFAULT_WARMTH_LEVEL
        self._state["platform_categories"] = copy.deepcopy(platform_categories)
        self._state["input_history"] = list(input_history)
        self._state["optimization_history"] = list(optimization_history)
        self._state["fact_vault_entries"] = list(fact_vault_entries)
        self._state["glossary_entries"] = list(glossary_entries or [])
        self._state["last_ingest_result"] = None
        self._state["campaign_plan"] = None

    def select_platform(
        self, platform_id: str, active_platforms: Optional[List[str]] = None
    ) -> str:
        """Update active platform while guaranteeing `platform_id` stays inside `active_platforms`."""
        raw_plats = (
            self._state.get("active_platforms")
            if active_platforms is None
            else active_platforms
        )
        plats = list(raw_plats) if raw_plats else list(DEFAULT_ACTIVE_PLATFORMS)
        resolved = platform_id if platform_id in plats else plats[0]
        self._state["active_platforms"] = plats
        self._state["platform_id"] = resolved
        return resolved
