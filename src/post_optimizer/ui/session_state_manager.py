"""
Centralized session state management for DSPy Social Content Optimizer v9.
Uses copy.deepcopy() for all defaults to prevent cross-session state leakage.
"""

import copy
from typing import Any, Dict, List, Optional

import streamlit as st

from post_optimizer.constants import (
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_ADAPTER,
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_ENABLE_STREAMING,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_FREE_MODELS_ONLY,
    DEFAULT_ITERATIONS,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEFAULT_OPTIMIZATION_STRATEGY,
    DEFAULT_PARALLEL_ANGLES,
    DEFAULT_PATIENCE,
    DEFAULT_PERSONA_ID,
    DEFAULT_PLATFORM_ID,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_STUDIO_MODE,
    DEFAULT_THREAD_LENGTH,
    DEFAULT_USE_CACHE,
    DEFAULT_USE_COMPILED_VOICE,
    DEFAULT_VOICE_STRATEGY,
    DEFAULT_WARMTH_LEVEL,
    DEFAULT_WORKSPACE_ID,
)
from post_optimizer.models import (
    CategoryConfig,
    FactVaultEntry,
    GlossaryEntry,
    OptimizationRecord,
    TokenUsage,
    Workspace,
)
from post_optimizer.ui.state.composer_state import ComposerStateController
from post_optimizer.ui.state.run_state import RunStateController
from post_optimizer.ui.state.types import SessionStateLike
from post_optimizer.ui.state.workspace_state import WorkspaceStateController


class SessionStateManager:
    """Manages Streamlit session state initialization and updates."""

    STATE_DEFAULTS: Dict[str, Any] = {
        "active_workspace_id": DEFAULT_WORKSPACE_ID,
        "fact_vault_entries": [],
        "glossary_entries": [],
        "platform_id": DEFAULT_PLATFORM_ID,
        "active_platforms": list(DEFAULT_ACTIVE_PLATFORMS),
        "persona_id": DEFAULT_PERSONA_ID,
        "language": DEFAULT_LANGUAGE,
        "arabic_dialect": DEFAULT_ARABIC_DIALECT,
        "register_pack_id": DEFAULT_REGISTER_PACK_ID,
        "warmth_level": DEFAULT_WARMTH_LEVEL,
        "studio_mode": DEFAULT_STUDIO_MODE,
        "optimization_strategy": DEFAULT_OPTIMIZATION_STRATEGY,
        "voice_strategy": DEFAULT_VOICE_STRATEGY,
        "nudge_dismissed_keys": [],
        "polish_draft": False,
        "platform_categories": {},
        "best_content": "",
        "candidate_content": "",
        "best_score": 0.0,
        "iteration_count": 0,
        "optimization_running": False,
        "stop_requested": False,
        "scores_history": [],
        "selected_model": DEFAULT_MODEL,
        "evaluator_model": DEFAULT_EVALUATOR_MODEL,
        "free_models_only": DEFAULT_FREE_MODELS_ONLY,
        "adapter": DEFAULT_ADAPTER,
        "use_parallel_angles": DEFAULT_PARALLEL_ANGLES,
        "enable_streaming": DEFAULT_ENABLE_STREAMING,
        "use_compiled_voice": DEFAULT_USE_COMPILED_VOICE,
        "iterations": DEFAULT_ITERATIONS,
        "patience": DEFAULT_PATIENCE,
        "use_cache": DEFAULT_USE_CACHE,
        "thread_length": DEFAULT_THREAD_LENGTH,
        "add_numbering": True,
        "style_examples_text": "",
        "no_improvement_count": 0,
        "last_temperature": 0.7,
        "target_tweet_index": None,
        "run_token_usage": TokenUsage(),
        "parallel_candidates": [],
        "selected_angle_index": 0,
        "pairwise_matchups": [],
        "route_recommendation": None,
        "cascade_drafts": [],
        "cascade_usage": TokenUsage(),
        "generator_inputs": {},
        "evaluator_inputs": {},
        "input_history": [],
        "optimization_history": [],
        "current_run_id": None,
        "optimizing_text": "",
        "main_text_input": "",
        "_pending_input": None,
        "editing_anchor": False,
        "show_copy_box": False,
        "history_selector": "",
        "run_seed": 0,
        "completion_message": "",
        "last_error": "",
        "steer_notice": "",
        "gepa_custom_examples": "",
        "gepa_last_message": "",
        "last_ingest_result": None,
        "campaign_plan": None,
        "campaign_brief_input": "",
        "_pending_campaign_brief": None,
    }

    @classmethod
    def initialize(
        cls,
        platform_categories: Dict[str, List[CategoryConfig]],
        input_history: List[str],
        optimization_history: List[OptimizationRecord],
        settings: Dict[str, Any],
        fact_vault_entries: List[FactVaultEntry] | None = None,
        glossary_entries: List[GlossaryEntry] | None = None,
    ) -> None:
        if "platform_categories" not in st.session_state:
            st.session_state.platform_categories = copy.deepcopy(platform_categories)
        if "input_history" not in st.session_state:
            st.session_state.input_history = list(input_history)
        if "optimization_history" not in st.session_state:
            st.session_state.optimization_history = list(optimization_history)
        if "fact_vault_entries" not in st.session_state:
            st.session_state.fact_vault_entries = list(fact_vault_entries or [])
        if "glossary_entries" not in st.session_state:
            st.session_state.glossary_entries = list(glossary_entries or [])

        setting_keys = [
            ("active_workspace_id", DEFAULT_WORKSPACE_ID),
            ("selected_model", DEFAULT_MODEL),
            (
                "evaluator_model",
                settings.get("selected_model", DEFAULT_EVALUATOR_MODEL),
            ),
            ("free_models_only", DEFAULT_FREE_MODELS_ONLY),
            ("adapter", DEFAULT_ADAPTER),
            ("use_parallel_angles", DEFAULT_PARALLEL_ANGLES),
            ("enable_streaming", DEFAULT_ENABLE_STREAMING),
            ("use_compiled_voice", DEFAULT_USE_COMPILED_VOICE),
            ("iterations", DEFAULT_ITERATIONS),
            ("patience", DEFAULT_PATIENCE),
            ("use_cache", DEFAULT_USE_CACHE),
            ("platform_id", DEFAULT_PLATFORM_ID),
            ("active_platforms", list(DEFAULT_ACTIVE_PLATFORMS)),
            ("persona_id", DEFAULT_PERSONA_ID),
            ("language", DEFAULT_LANGUAGE),
            ("arabic_dialect", DEFAULT_ARABIC_DIALECT),
            ("register_pack_id", DEFAULT_REGISTER_PACK_ID),
            ("warmth_level", DEFAULT_WARMTH_LEVEL),
            ("studio_mode", DEFAULT_STUDIO_MODE),
            ("optimization_strategy", DEFAULT_OPTIMIZATION_STRATEGY),
            ("voice_strategy", DEFAULT_VOICE_STRATEGY),
        ]
        skip_keys = {
            "platform_categories",
            "input_history",
            "optimization_history",
            "fact_vault_entries",
            "glossary_entries",
        }
        for key, fallback in setting_keys:
            skip_keys.add(key)
            if key not in st.session_state:
                st.session_state[key] = copy.deepcopy(settings.get(key, fallback))

        for key, default_value in cls.STATE_DEFAULTS.items():
            if key not in st.session_state and key not in skip_keys:
                st.session_state[key] = copy.deepcopy(default_value)

    @classmethod
    def workspace(
        cls, state: Optional[SessionStateLike] = None
    ) -> WorkspaceStateController:
        return WorkspaceStateController(st.session_state if state is None else state)

    @classmethod
    def run(cls, state: Optional[SessionStateLike] = None) -> RunStateController:
        return RunStateController(st.session_state if state is None else state)

    @classmethod
    def composer(
        cls, state: Optional[SessionStateLike] = None
    ) -> ComposerStateController:
        return ComposerStateController(st.session_state if state is None else state)

    @classmethod
    def apply_workspace_switch(
        cls,
        workspace: Workspace,
        platform_categories: Dict[str, List[CategoryConfig]],
        input_history: List[str],
        optimization_history: List[OptimizationRecord],
        fact_vault_entries: List[FactVaultEntry],
        glossary_entries: List[GlossaryEntry] | None = None,
    ) -> None:
        """Swap isolated workspace state cleanly when switching brands/clients."""
        cls.workspace().switch_workspace(
            workspace,
            platform_categories=platform_categories,
            input_history=input_history,
            optimization_history=optimization_history,
            fact_vault_entries=fact_vault_entries,
            glossary_entries=glossary_entries,
        )
        cls.reset_optimization_state()

    @classmethod
    def reset_optimization_state(cls) -> None:
        cls.run().reset_run()

    @classmethod
    def get(cls, key: str, default: Any = None) -> Any:
        return st.session_state.get(key, default)

    @classmethod
    def set(cls, key: str, value: Any) -> None:
        st.session_state[key] = value

    @classmethod
    def update(cls, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            st.session_state[key] = value
