"""
Main Streamlit entry point for Content Studio (DSPy 3.5).
Delegates sidebar configuration to `ui/sidebar.py`, tab orchestration to `ui/tabs/`,
and presentation views to `ui/views/`, while preserving all module-level test seams.
"""

from typing import Dict, Optional, Tuple

import streamlit as st

from post_optimizer.constants import (
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_ADAPTER,
    DEFAULT_MODEL,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_USE_CACHE,
    DEFAULT_VOICE_STRATEGY,
    DEFAULT_WARMTH_LEVEL,
    DEFAULT_WORKSPACE_ID,
    PAGE_LAYOUT,
    PAGE_TITLE,
)
from post_optimizer.core.prompt_formatting import format_fact_vault_for_prompt
from post_optimizer.models import ModelPricing, Workspace
from post_optimizer.services.packs import get_pack as get_register_pack
from post_optimizer.services.runs import (
    list_runs as load_optimization_history,
)
from post_optimizer.services.runs import (
    load_input_history,
)
from post_optimizer.services.workspaces import (
    get_workspace,
    list_facts,
    list_glossary,
    load_settings,
    save_settings,
)
from post_optimizer.services.workspaces import (
    load_platform_rubrics as load_all_platform_categories,
)
from post_optimizer.shared.settings import build_settings_dict
from post_optimizer.ui.cache import (
    cached_get_profile_info,
    cached_openrouter_catalog,
    get_cached_dspy_lm,
    get_cached_evaluator_lm,
)
from post_optimizer.ui.runtime_config import StudioRuntimeConfig, UiRuntimeDeps
from post_optimizer.ui.session_state_manager import SessionStateManager
from post_optimizer.ui.sidebar import (
    render_sidebar_configuration as _render_sidebar_configuration,
)
from post_optimizer.ui.tabs import (
    render_campaign_tab,
    render_composer_tab,
    render_vault_tab,
    render_voice_tab,
)
from post_optimizer.ui.views.styles import render_custom_css, render_main_header
from post_optimizer.utils import initialize_dspy as _utils_initialize_dspy

# Thin wrappers preserving module-level monkeypatch seams for AppTest suites
get_dspy_lm = get_cached_dspy_lm
get_evaluator_lm = get_cached_evaluator_lm


def initialize_dspy(
    model_name: str = DEFAULT_MODEL,
    use_cache: bool = DEFAULT_USE_CACHE,
    adapter_key: str = DEFAULT_ADAPTER,
) -> bool:
    """Validate API key availability and configure DSPy cache (delegates to `utils`)."""
    return _utils_initialize_dspy(model_name, use_cache, adapter_key=adapter_key)


def fetch_openrouter_models(free_only: bool = False) -> Dict[str, str]:
    models, _ = cached_openrouter_catalog(free_only=free_only)
    return models


def _fetch_catalog_and_pricing(
    free_only: bool = False,
) -> Tuple[Dict[str, str], Dict[str, ModelPricing]]:
    models = fetch_openrouter_models(free_only=free_only)
    try:
        _, pricing_map = cached_openrouter_catalog(free_only=free_only)
    except Exception:
        pricing_map = {}
    return dict(models), dict(pricing_map)


def initialize_session_state() -> None:
    settings = load_settings()
    ws_id = str(settings.get("active_workspace_id") or DEFAULT_WORKSPACE_ID)
    ws = get_workspace(ws_id) or get_workspace(DEFAULT_WORKSPACE_ID)
    if ws is not None:
        ws_id = ws.id
        settings["active_workspace_id"] = ws_id
        if ws_id != DEFAULT_WORKSPACE_ID:
            settings["active_platforms"] = list(
                ws.active_platforms or DEFAULT_ACTIVE_PLATFORMS
            )
            settings["persona_id"] = ws.default_persona
            settings["arabic_dialect"] = ws.default_dialect
            settings["register_pack_id"] = ws.default_register_pack
            if settings.get("platform_id") not in settings["active_platforms"]:
                settings["platform_id"] = settings["active_platforms"][0]
        elif ws.default_register_pack and not settings.get("register_pack_id"):
            settings["register_pack_id"] = ws.default_register_pack

    platform_categories = load_all_platform_categories(workspace_id=ws_id)
    input_history = load_input_history(workspace_id=ws_id)
    opt_history = load_optimization_history(workspace_id=ws_id)
    facts = list_facts(workspace_id=ws_id)
    glossary_items = list_glossary(workspace_id=ws_id)
    SessionStateManager.initialize(
        platform_categories=platform_categories,
        input_history=input_history,
        optimization_history=opt_history,
        settings=settings,
        fact_vault_entries=facts,
        glossary_entries=glossary_items,
    )


def _persist_current_settings(**overrides) -> None:
    payload = build_settings_dict(
        selected_model=overrides.get("selected_model", st.session_state.selected_model),
        evaluator_model=overrides.get(
            "evaluator_model", st.session_state.evaluator_model
        ),
        iterations=int(overrides.get("iterations", st.session_state.iterations)),
        patience=int(overrides.get("patience", st.session_state.patience)),
        use_cache=bool(overrides.get("use_cache", st.session_state.use_cache)),
        adapter=overrides.get("adapter", st.session_state.adapter),
        use_parallel_angles=bool(
            overrides.get("use_parallel_angles", st.session_state.use_parallel_angles)
        ),
        enable_streaming=bool(
            overrides.get("enable_streaming", st.session_state.enable_streaming)
        ),
        use_compiled_voice=bool(
            overrides.get("use_compiled_voice", st.session_state.use_compiled_voice)
        ),
        platform_id=overrides.get("platform_id", st.session_state.platform_id),
        active_platforms=overrides.get(
            "active_platforms", st.session_state.active_platforms
        ),
        persona_id=overrides.get("persona_id", st.session_state.persona_id),
        language=overrides.get("language", st.session_state.language),
        free_models_only=bool(
            overrides.get("free_models_only", st.session_state.free_models_only)
        ),
        arabic_dialect=overrides.get(
            "arabic_dialect", st.session_state.arabic_dialect
        ),
        studio_mode=overrides.get("studio_mode", st.session_state.studio_mode),
        optimization_strategy=overrides.get(
            "optimization_strategy", st.session_state.optimization_strategy
        ),
        active_workspace_id=overrides.get(
            "active_workspace_id",
            st.session_state.get("active_workspace_id", DEFAULT_WORKSPACE_ID),
        ),
        voice_strategy=overrides.get(
            "voice_strategy",
            st.session_state.get("voice_strategy", DEFAULT_VOICE_STRATEGY),
        ),
        register_pack_id=overrides.get(
            "register_pack_id",
            st.session_state.get("register_pack_id", DEFAULT_REGISTER_PACK_ID),
        ),
        warmth_level=overrides.get(
            "warmth_level",
            st.session_state.get("warmth_level", DEFAULT_WARMTH_LEVEL),
        ),
    )
    save_settings(payload)


def _switch_active_workspace(target_ws: Workspace) -> None:
    """Switch session state and persisted active workspace cleanly in one action."""
    rubrics = load_all_platform_categories(workspace_id=target_ws.id)
    inputs = load_input_history(workspace_id=target_ws.id)
    runs = load_optimization_history(workspace_id=target_ws.id)
    facts = list_facts(workspace_id=target_ws.id)
    glossary_items = list_glossary(workspace_id=target_ws.id)
    SessionStateManager.apply_workspace_switch(
        workspace=target_ws,
        platform_categories=rubrics,
        input_history=inputs,
        optimization_history=runs,
        fact_vault_entries=facts,
        glossary_entries=glossary_items,
    )
    st.session_state["_pending_register_pack_id"] = st.session_state.register_pack_id
    st.session_state["_pending_workspace_id"] = target_ws.id
    _persist_current_settings(
        active_workspace_id=target_ws.id,
        active_platforms=st.session_state.active_platforms,
        platform_id=st.session_state.platform_id,
        persona_id=st.session_state.persona_id,
        arabic_dialect=st.session_state.arabic_dialect,
        register_pack_id=st.session_state.register_pack_id,
        warmth_level=st.session_state.warmth_level,
    )


def _build_runtime_deps() -> UiRuntimeDeps:
    return UiRuntimeDeps(
        cached_openrouter_catalog=cached_openrouter_catalog,
        cached_get_profile_info=cached_get_profile_info,
        initialize_dspy=initialize_dspy,
        get_dspy_lm=get_dspy_lm,
        get_evaluator_lm=get_evaluator_lm,
        fetch_catalog_and_pricing=_fetch_catalog_and_pricing,
        persist_current_settings=_persist_current_settings,
        switch_active_workspace=_switch_active_workspace,
    )


def render_sidebar_configuration(
    deps: Optional[UiRuntimeDeps] = None,
) -> StudioRuntimeConfig:
    """Sidebar wrapper binding `UiRuntimeDeps` from `ui.app` (preserves module monkeypatch seam)."""
    return _render_sidebar_configuration(deps or _build_runtime_deps())


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, layout=PAGE_LAYOUT)
    render_custom_css()
    initialize_session_state()

    deps = _build_runtime_deps()
    cfg = render_sidebar_configuration(deps)
    active_workspace = cfg.active_workspace
    ws_label = (
        active_workspace.name
        if active_workspace.id != DEFAULT_WORKSPACE_ID
        else ""
    )
    render_main_header(studio_mode=cfg.studio_mode, workspace_name=ws_label)

    try:
        deps.initialize_dspy(
            cfg.gen_model, st.session_state.use_cache, adapter_key=cfg.adapter_key
        )
    except Exception as e:
        st.error(f"Failed to initialize DSPy: {str(e)}")
        return

    workspace_facts = list_facts(workspace_id=active_workspace.id)
    st.session_state.fact_vault_entries = workspace_facts
    fact_vault_text, banned_phrases = format_fact_vault_for_prompt(workspace_facts)
    workspace_glossary = list_glossary(workspace_id=active_workspace.id)
    st.session_state.glossary_entries = workspace_glossary
    active_register_pack = get_register_pack(cfg.register_pack_id)

    tab_opt, tab_campaign, tab_vault, tab_gepa = st.tabs(
        [
            "Content Studio",
            "Weekly Campaign",
            "Brand & Fact Vault",
            "Train My Voice (GEPA)",
        ]
    )

    with tab_campaign:
        render_campaign_tab(
            cfg,
            deps,
            banned_phrases=banned_phrases,
            active_register_pack=active_register_pack,
        )

    with tab_vault:
        render_vault_tab(
            cfg,
            workspace_facts=workspace_facts,
            workspace_glossary=workspace_glossary,
            active_register_pack=active_register_pack,
        )

    with tab_gepa:
        render_voice_tab(
            cfg,
            deps,
            fact_vault_text=fact_vault_text,
            banned_phrases=banned_phrases,
        )

    with tab_opt:
        render_composer_tab(
            cfg,
            deps,
            fact_vault_text=fact_vault_text,
            banned_phrases=banned_phrases,
            workspace_glossary=workspace_glossary,
            active_register_pack=active_register_pack,
        )


if __name__ == "__main__":
    main()
