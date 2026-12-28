"""
Main Streamlit entry point for Content Studio v9 (DSPy 3.5).
Features:
- Creator Mode (distraction-free default) vs DSPy Lab Mode (full technical controls)
- Fast 3-Angle -> Hard Gate -> Pairwise Tournament Judge (default) + optional Hill-Climbing Loop
- Wide tabbed workspace: Preview (with visual fold line, inline Edit & Save, top-level Copy,
  Angle Switcher, & 1-click Surgical Steering Chips + deterministic Lock Hook), Judge Critique,
  Diff & Score, and Parallel Cascade
- 4 Arabic Dialect Presets + RTL support + OpenRouter USD cost tracking
"""

from pathlib import Path
from typing import Dict, Tuple

import dspy
import streamlit as st

from post_optimizer.constants import (
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_VOICE_STRATEGY,
    DEFAULT_WARMTH_LEVEL,
    DEFAULT_WORKSPACE_ID,
    GEPA_DEFAULT_BUDGET,
    HISTORY_RECENT_COUNT,
    HISTORY_RECENT_INDICATOR,
    HISTORY_TRUNCATE_LENGTH,
    INPUT_HEIGHT,
    LANGUAGE_OPTIONS,
    MAX_THREAD_LENGTH,
    MIN_THREAD_LENGTH,
    PAGE_LAYOUT,
    PAGE_TITLE,
    VOICE_STRATEGIES,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.core.angles import (
    PairwiseJudgeModule,
    PairwiseTournamentOptimizer,
    ParallelAngleExplorerModule,
)
from post_optimizer.core.campaign import MultiAngleCampaignGeneratorModule
from post_optimizer.core.cascade import CascadeRepurposerModule
from post_optimizer.core.evaluator import ThreadEvaluatorModule, TweetEvaluatorModule
from post_optimizer.core.gepa_trainer import (
    apply_compiled_profile_to_module,
    build_gepa_dataset,
    compile_voice_with_gepa,
    is_gepa_available,
)
from post_optimizer.core.hill_climbing import (
    HillClimbingOptimizer,
    SurgicalThreadOptimizer,
)
from post_optimizer.core.register_packs import (
    get_register_pack,
    list_register_packs,
)
from post_optimizer.core.router import ContentRouterModule
from post_optimizer.core.single_generator import TweetGeneratorModule
from post_optimizer.core.steerer import (
    SurgicalPostSteererModule,
    extract_first_line_hook,
)
from post_optimizer.core.thread_engine import (
    SurgicalTweetRefinerModule,
    ThreadDrafterModule,
    ThreadOutlineModule,
)
from post_optimizer.core.voice_learning import (
    compute_voice_nudge_status,
    retrieve_dynamic_few_shot_winners,
)
from post_optimizer.helpers import (
    build_settings_dict,
    collect_lm_history_usage,
    format_fact_vault_for_prompt,
    parse_style_examples_text,
    slugify_workspace_id,
    snapshot_lm_history,
)
from post_optimizer.lm_factory import (
    get_available_adapters,
    get_dspy_adapter,
)
from post_optimizer.models import ModelPricing, VoiceProfileRecord, Workspace
from post_optimizer.platforms import (
    ARABIC_DIALECT_PRESETS,
    PERSONA_PRESETS,
    PLATFORM_PROFILES,
    WARMTH_LEVEL_PRESETS,
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
    get_steering_preset,
    get_warmth_preset,
)
from post_optimizer.ui.cache import (
    cached_get_profile_info,
    cached_openrouter_catalog,
    get_cached_dspy_lm,
    get_cached_evaluator_lm,
)
from post_optimizer.ui.optimization_manager import OptimizationManager
from post_optimizer.ui.runtime_config import StudioRuntimeConfig
from post_optimizer.ui.session_state_manager import SessionStateManager
from post_optimizer.ui.ui_components import (
    render_campaign_generator_tab,
    render_cascade_section,
    render_category_management,
    render_custom_css,
    render_diff_and_score_tab,
    render_fact_vault_tab,
    render_gepa_trainer_tab,
    render_ingest_panel,
    render_inspector_panels,
    render_judge_critique_tab,
    render_main_header,
    render_personal_pack_extractor_panel,
    render_preview_workspace,
    render_route_recommendation,
    render_run_outcome_bar,
    render_saved_results_history,
    render_telemetry_strip,
    render_voice_nudge_banner,
)
from post_optimizer.utils import (
    add_to_input_history,
    delete_workspace,
    ensure_database_migrated,
    export_database_json,
    get_database,
    get_workspace,
    initialize_dspy,
    list_facts,
    list_glossary,
    list_voice_profile_records,
    list_workspaces,
    load_all_platform_categories,
    load_input_history,
    load_optimization_history,
    load_settings,
    save_cascade_outputs_for_run,
    save_input_history,
    save_settings,
    update_run_feedback,
    upsert_voice_profile_record,
    upsert_workspace,
)

# Thin wrappers so tests can patch cleanly and UI leverages ui/cache.py
get_dspy_lm = get_cached_dspy_lm
get_evaluator_lm = get_cached_evaluator_lm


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
    ensure_database_migrated()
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


def _safe_index(value: str, mapping: dict) -> int:
    values = list(mapping.values())
    return values.index(value) if value in values else 0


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
    _persist_current_settings(
        active_workspace_id=target_ws.id,
        active_platforms=st.session_state.active_platforms,
        platform_id=st.session_state.platform_id,
        persona_id=st.session_state.persona_id,
        arabic_dialect=st.session_state.arabic_dialect,
        register_pack_id=st.session_state.register_pack_id,
        warmth_level=st.session_state.warmth_level,
    )


def render_sidebar_configuration() -> StudioRuntimeConfig:
    with st.sidebar:
        is_lab = st.session_state.studio_mode == "lab"
        st.header("Studio setup" if not is_lab else "DSPy Lab setup")

        # Workspace Switcher (multi-brand / client isolation)
        workspaces = list_workspaces()
        ws_by_id = {w.id: w for w in workspaces}
        current_ws_id = st.session_state.get(
            "active_workspace_id", DEFAULT_WORKSPACE_ID
        )
        if current_ws_id not in ws_by_id:
            current_ws_id = workspaces[0].id
            st.session_state.active_workspace_id = current_ws_id

        ws_ids = list(ws_by_id.keys())
        selected_ws_id = st.selectbox(
            "Workspace",
            options=ws_ids,
            index=ws_ids.index(current_ws_id),
            format_func=lambda wid: ws_by_id[wid].name,
            key="workspace_switcher_select",
        )
        if selected_ws_id != current_ws_id:
            _switch_active_workspace(ws_by_id[selected_ws_id])
            st.rerun()

        active_workspace = ws_by_id[selected_ws_id]

        with st.expander("Manage workspaces", expanded=False):
            new_ws_name = st.text_input(
                "New workspace name",
                placeholder="e.g., Roast Lab Cairo",
                key="new_workspace_name_input",
            )
            if st.button(
                "Create workspace",
                key="create_workspace_btn",
                width="stretch",
            ):
                clean_name = new_ws_name.strip()
                if clean_name:
                    new_id = slugify_workspace_id(clean_name)
                    suffix = 2
                    base_id = new_id
                    while new_id in ws_by_id:
                        new_id = f"{base_id}_{suffix}"
                        suffix += 1
                    created = upsert_workspace(
                        Workspace(
                            id=new_id,
                            name=clean_name,
                            active_platforms=list(st.session_state.active_platforms),
                            default_persona=st.session_state.persona_id,
                            default_dialect=st.session_state.arabic_dialect,
                            default_register_pack=st.session_state.get(
                                "register_pack_id", DEFAULT_REGISTER_PACK_ID
                            ),
                        )
                    )
                    _switch_active_workspace(created)
                    st.rerun()
                else:
                    st.warning("Enter a workspace name first.")

            if active_workspace.id != DEFAULT_WORKSPACE_ID:
                if st.button(
                    f"Delete '{active_workspace.name}'",
                    key="delete_active_workspace_btn",
                    width="stretch",
                ):
                    delete_workspace(active_workspace.id)
                    fallback_ws = get_workspace(DEFAULT_WORKSPACE_ID) or list_workspaces()[0]
                    _switch_active_workspace(fallback_ws)
                    st.rerun()

        all_pids = list(PLATFORM_PROFILES.keys())
        new_active = list(st.session_state.active_platforms)
        if is_lab:
            new_active = st.multiselect(
                "My active platforms",
                options=all_pids,
                default=st.session_state.active_platforms,
                format_func=lambda pid: PLATFORM_PROFILES[pid].short_label,
                help="Show only the platforms you publish to.",
            )
            if not new_active:
                new_active = [st.session_state.platform_id]

        current_pid = st.session_state.platform_id
        if current_pid not in new_active:
            current_pid = new_active[0]

        new_platform_id = st.selectbox(
            "Anchor Platform",
            options=new_active,
            index=new_active.index(current_pid),
            format_func=lambda pid: PLATFORM_PROFILES[pid].name,
        )
        active_platform = get_platform_profile(new_platform_id)

        if new_platform_id != st.session_state.platform_id:
            st.session_state.platform_id = new_platform_id
            st.session_state.active_platforms = new_active
            _persist_current_settings(
                platform_id=new_platform_id, active_platforms=new_active
            )
            SessionStateManager.reset_optimization_state()
            st.rerun()

        if active_platform.kind == "multi":
            st.session_state.thread_length = st.slider(
                f"Target {active_platform.item_label}s count",
                min_value=MIN_THREAD_LENGTH,
                max_value=MAX_THREAD_LENGTH,
                value=st.session_state.thread_length,
            )
            if active_platform.id == "x_thread":
                st.session_state.add_numbering = st.checkbox(
                    "Reserve space & add numbering (1/N)",
                    value=st.session_state.add_numbering,
                )

        persona_ids = list(PERSONA_PRESETS.keys())
        new_persona_id = st.selectbox(
            "Voice & goal preset",
            options=persona_ids,
            index=persona_ids.index(st.session_state.persona_id)
            if st.session_state.persona_id in persona_ids
            else 0,
            format_func=lambda pid: PERSONA_PRESETS[pid].label,
        )

        lang_labels = list(LANGUAGE_OPTIONS.keys())
        lang_choice = st.selectbox(
            "Output language",
            options=lang_labels,
            index=_safe_index(st.session_state.language, LANGUAGE_OPTIONS),
        )
        new_language = LANGUAGE_OPTIONS[lang_choice]

        new_dialect = st.session_state.arabic_dialect
        new_register_pack_id = str(
            st.session_state.get("register_pack_id", DEFAULT_REGISTER_PACK_ID) or ""
        )
        new_warmth_level = str(
            st.session_state.get("warmth_level", DEFAULT_WARMTH_LEVEL) or ""
        )
        if new_language in ("ar", "auto"):
            dialect_ids = list(ARABIC_DIALECT_PRESETS.keys())
            new_dialect = st.selectbox(
                "Arabic dialect",
                options=dialect_ids,
                index=dialect_ids.index(st.session_state.arabic_dialect)
                if st.session_state.arabic_dialect in dialect_ids
                else 0,
                format_func=lambda did: ARABIC_DIALECT_PRESETS[did].label,
                help="Applied whenever generating Arabic output.",
            )
            available_packs = list_register_packs()
            pack_map = {"": "None (Standard Dialect Only)"}
            for p in available_packs:
                pack_map[p.id] = p.name
            pack_ids = list(pack_map.keys())
            pending_pack = st.session_state.pop("_pending_register_pack_id", None)
            if pending_pack is not None:
                safe_pending = pending_pack if pending_pack in pack_ids else ""
                st.session_state.register_pack_id = safe_pending
                st.session_state.register_pack_select = safe_pending
                new_register_pack_id = safe_pending
            elif (
                "register_pack_select" in st.session_state
                and st.session_state["register_pack_select"] not in pack_ids
            ):
                st.session_state.register_pack_select = ""
                st.session_state.register_pack_id = ""
                new_register_pack_id = ""
            prev_pack_id = str(
                st.session_state.get("register_pack_id", DEFAULT_REGISTER_PACK_ID) or ""
            )
            new_register_pack_id = st.selectbox(
                "Arabic Register Pack",
                options=pack_ids,
                index=pack_ids.index(new_register_pack_id)
                if new_register_pack_id in pack_ids
                else 0,
                format_func=lambda pid: pack_map[pid],
                key="register_pack_select",
                help="Pluggable Arabic voice pack (Seed Corpus + Preferred Glossary + Platform Tone Shift).",
            )
            warmth_options = ["", *WARMTH_LEVEL_ORDER]
            if new_register_pack_id != prev_pack_id and new_register_pack_id:
                # Reset stale Warmth Dial override back to pack default when switching packs
                st.session_state["warmth_register_dial_slider"] = ""
                new_warmth_level = ""
            safe_warmth = new_warmth_level if new_warmth_level in warmth_options else ""
            new_warmth_level = st.select_slider(
                "Warmth / Register Dial",
                options=warmth_options,
                value=safe_warmth,
                format_func=lambda wid: (
                    "Auto (Pack Default)"
                    if not wid
                    else WARMTH_LEVEL_PRESETS[wid].short_label
                ),
                key="warmth_register_dial_slider",
                help="Adjust reader distance across 4 levels: Formal Calm -> White Arabic -> Educated Colloquial -> Warm & Conversational.",
            )
            active_warmth_preset = get_warmth_preset(new_warmth_level)
            if active_warmth_preset is not None:
                st.caption(f"{active_warmth_preset.label} — {active_warmth_preset.description}")

        # Default technical values from session state (preserved cleanly in Creator Mode)
        free_only = bool(st.session_state.free_models_only)
        new_gen_model = st.session_state.selected_model
        new_eval_model = st.session_state.evaluator_model
        new_adapter = st.session_state.adapter
        new_strategy = st.session_state.optimization_strategy
        new_voice_strategy = st.session_state.get(
            "voice_strategy", DEFAULT_VOICE_STRATEGY
        )
        use_parallel = bool(st.session_state.use_parallel_angles)
        enable_streaming = bool(st.session_state.enable_streaming)
        use_compiled_voice = bool(st.session_state.use_compiled_voice)
        use_cache = bool(st.session_state.use_cache)
        iterations = int(st.session_state.iterations)
        patience = int(st.session_state.patience)

        profile_info = cached_get_profile_info(
            active_platform.id, workspace_id=active_workspace.id
        )

        available_models: Dict[str, str] = {}
        pricing_map: Dict[str, ModelPricing] = {}

        if is_lab:
            st.divider()
            st.subheader("Engine & model settings")

            strategy_options = {
                "⚡ Pairwise 3-Angle (Fast & low token)": "pairwise",
                "🔬 Hill-Climbing Loop (Iterative)": "hill_climbing",
            }
            strategy_labels = list(strategy_options.keys())
            strategy_choice = st.selectbox(
                "Single-post engine",
                options=strategy_labels,
                index=_safe_index(st.session_state.optimization_strategy, strategy_options),
            )
            new_strategy = strategy_options[strategy_choice]

            voice_labels = list(VOICE_STRATEGIES.keys())
            voice_choice = st.selectbox(
                "Voice learning strategy",
                options=voice_labels,
                index=_safe_index(new_voice_strategy, VOICE_STRATEGIES),
                help="Dynamic Few-Shot retrieves top human-edited winners at $0 compile cost (default).",
            )
            new_voice_strategy = VOICE_STRATEGIES[voice_choice]

            filter_col, refresh_col = st.columns([3, 1])
            with filter_col:
                prev_free_only = bool(st.session_state.get("free_models_only", True))
                free_only = st.checkbox(
                    "Free models only",
                    value=prev_free_only,
                    key="free_models_only_checkbox",
                )
            with refresh_col:
                if st.button("🔄", help="Refresh OpenRouter models list"):
                    cached_openrouter_catalog.clear()
                    st.rerun()

            available_models, pricing_map = _fetch_catalog_and_pricing(
                free_only=free_only
            )
            if free_only == prev_free_only:
                for saved_id in (
                    st.session_state.selected_model,
                    st.session_state.evaluator_model,
                ):
                    if saved_id and saved_id not in available_models.values():
                        available_models[f"{saved_id} (saved)"] = saved_id

            st.caption(f"Loaded {len(available_models)} OpenRouter models.")

            model_names = list(available_models.keys())
            gen_name = st.selectbox(
                "Generator model",
                options=model_names,
                index=_safe_index(st.session_state.selected_model, available_models),
            )
            eval_name = st.selectbox(
                "Evaluator model (temp 0.0)",
                options=model_names,
                index=_safe_index(st.session_state.evaluator_model, available_models),
            )
            new_gen_model = available_models[gen_name]
            new_eval_model = available_models[eval_name]

            available_adapters = get_available_adapters()
            adapter_names = list(available_adapters.keys())
            adapter_label = st.selectbox(
                "DSPy adapter",
                options=adapter_names,
                index=_safe_index(st.session_state.adapter, available_adapters),
            )
            new_adapter = available_adapters[adapter_label]

            use_parallel = st.checkbox(
                "Parallel 3-Angle opening",
                value=bool(st.session_state.use_parallel_angles),
            )
            enable_streaming = st.checkbox(
                "Live streaming (dspy.streamify)",
                value=bool(st.session_state.enable_streaming),
            )
            use_compiled_voice = st.checkbox(
                "Use compiled voice profile (GEPA)",
                value=bool(st.session_state.use_compiled_voice),
                disabled=not profile_info.exists,
                help=(
                    f"Active profile: {Path(profile_info.path).name}"
                    if profile_info.exists
                    else f"Train a profile for {active_platform.short_label} in the Voice tab first."
                ),
            )
            if profile_info.exists and use_compiled_voice:
                st.caption(f"Using voice profile `{Path(profile_info.path).name}`")

            use_cache = st.checkbox("Enable DSPy cache", value=st.session_state.use_cache)

            if new_strategy == "hill_climbing" or active_platform.kind == "multi":
                st.divider()
                st.subheader("Iterative loop limits")
                iterations = int(
                    st.number_input(
                        "Max iterations",
                        min_value=1,
                        max_value=50,
                        value=int(st.session_state.iterations),
                    )
                )
                patience = int(
                    st.number_input(
                        "Patience (early stop)",
                        min_value=1,
                        max_value=25,
                        value=int(st.session_state.patience),
                    )
                )

            st.divider()
            render_category_management(
                active_platform, workspace_id=active_workspace.id
            )

            st.divider()
            with st.expander("Storage & JSON export", expanded=False):
                db_instance = get_database()
                st.caption(
                    f"SQLite `{Path(db_instance.db_path).name}` "
                    f"(journal: `{db_instance.get_journal_mode()}`)"
                )
                st.download_button(
                    "Export all data (JSON)",
                    data=export_database_json(),
                    file_name="post_optimizer_backup.json",
                    mime="application/json",
                    key="export_db_json_sidebar_btn",
                    width="stretch",
                )
        else:
            # Creator Mode: still pull cached pricing map silently without rendering model controls
            available_models, pricing_map = _fetch_catalog_and_pricing(
                free_only=free_only
            )
            if profile_info.exists and use_compiled_voice:
                st.caption(f"Voice profile active: `{Path(profile_info.path).name}`")

        st.divider()
        lab_toggle = st.toggle(
            "⚙️ DSPy Lab Mode",
            value=is_lab,
            key="dspy_lab_mode_toggle",
            help="Show advanced model, adapter, rubric, and DSPy diagnostic controls.",
        )
        new_studio_mode = "lab" if lab_toggle else "creator"

        changed = (
            new_gen_model != st.session_state.selected_model
            or new_eval_model != st.session_state.evaluator_model
            or free_only != st.session_state.free_models_only
            or new_adapter != st.session_state.adapter
            or new_strategy != st.session_state.optimization_strategy
            or new_voice_strategy
            != st.session_state.get("voice_strategy", DEFAULT_VOICE_STRATEGY)
            or use_parallel != st.session_state.use_parallel_angles
            or enable_streaming != st.session_state.enable_streaming
            or use_compiled_voice != st.session_state.use_compiled_voice
            or use_cache != st.session_state.use_cache
            or iterations != st.session_state.iterations
            or patience != st.session_state.patience
            or new_platform_id != st.session_state.platform_id
            or new_active != st.session_state.active_platforms
            or new_persona_id != st.session_state.persona_id
            or new_language != st.session_state.language
            or new_dialect != st.session_state.arabic_dialect
            or new_register_pack_id
            != st.session_state.get("register_pack_id", DEFAULT_REGISTER_PACK_ID)
            or new_warmth_level
            != st.session_state.get("warmth_level", DEFAULT_WARMTH_LEVEL)
            or new_studio_mode != st.session_state.studio_mode
        )
        if changed:
            SessionStateManager.update(
                selected_model=new_gen_model,
                evaluator_model=new_eval_model,
                free_models_only=free_only,
                adapter=new_adapter,
                optimization_strategy=new_strategy,
                voice_strategy=new_voice_strategy,
                use_parallel_angles=use_parallel,
                enable_streaming=enable_streaming,
                use_compiled_voice=use_compiled_voice,
                use_cache=use_cache,
                iterations=iterations,
                patience=patience,
                platform_id=new_platform_id,
                active_platforms=new_active,
                persona_id=new_persona_id,
                language=new_language,
                arabic_dialect=new_dialect,
                register_pack_id=new_register_pack_id,
                warmth_level=new_warmth_level,
                studio_mode=new_studio_mode,
            )
            _persist_current_settings()
            if (
                new_active != active_workspace.active_platforms
                or new_persona_id != active_workspace.default_persona
                or new_dialect != active_workspace.default_dialect
                or new_register_pack_id != active_workspace.default_register_pack
            ):
                active_workspace = upsert_workspace(
                    active_workspace.model_copy(
                        update={
                            "active_platforms": list(new_active),
                            "default_persona": new_persona_id,
                            "default_dialect": new_dialect,
                            "default_register_pack": new_register_pack_id,
                        }
                    )
                )
            if new_studio_mode != ("lab" if is_lab else "creator"):
                st.rerun()

    return StudioRuntimeConfig(
        active_workspace=active_workspace,
        available_models=available_models,
        pricing_map=pricing_map,
        active_platform=active_platform,
        active_platforms=new_active,
        active_persona=get_persona_preset(new_persona_id),
        output_language=new_language,
        arabic_dialect=new_dialect,
        register_pack_id=new_register_pack_id,
        warmth_level=new_warmth_level,
        studio_mode=new_studio_mode,
        optimization_strategy=new_strategy,
        voice_strategy=new_voice_strategy,
        gen_model=new_gen_model,
        eval_model=new_eval_model,
        adapter_key=new_adapter,
        use_parallel=use_parallel,
        enable_streaming=enable_streaming,
        active_compiled_voice=use_compiled_voice and profile_info.exists,
        iterations=iterations,
        patience=patience,
    )


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, layout=PAGE_LAYOUT)
    render_custom_css()
    initialize_session_state()

    cfg = render_sidebar_configuration()
    active_workspace = cfg.active_workspace
    available_models = cfg.available_models
    pricing_map = cfg.pricing_map
    active_platform = cfg.active_platform
    active_platforms = cfg.active_platforms
    active_persona = cfg.active_persona
    output_language = cfg.output_language
    arabic_dialect = cfg.arabic_dialect
    register_pack_id = cfg.register_pack_id
    warmth_level = cfg.warmth_level
    studio_mode = cfg.studio_mode
    optimization_strategy = cfg.optimization_strategy
    voice_strategy = cfg.voice_strategy
    gen_model = cfg.gen_model
    eval_model = cfg.eval_model
    adapter_key = cfg.adapter_key
    use_parallel = cfg.use_parallel
    enable_streaming = cfg.enable_streaming
    active_compiled_voice = cfg.active_compiled_voice
    iterations = cfg.iterations
    patience = cfg.patience

    is_lab = studio_mode == "lab"
    ws_label = (
        active_workspace.name
        if active_workspace.id != DEFAULT_WORKSPACE_ID
        else ""
    )
    render_main_header(studio_mode=studio_mode, workspace_name=ws_label)

    try:
        initialize_dspy(gen_model, st.session_state.use_cache, adapter_key=adapter_key)
    except Exception as e:
        st.error(f"Failed to initialize DSPy: {str(e)}")
        return

    workspace_facts = list_facts(workspace_id=active_workspace.id)
    st.session_state.fact_vault_entries = workspace_facts
    fact_vault_text, banned_phrases = format_fact_vault_for_prompt(workspace_facts)
    workspace_glossary = list_glossary(workspace_id=active_workspace.id)
    st.session_state.glossary_entries = workspace_glossary
    active_register_pack = get_register_pack(register_pack_id)

    tab_opt, tab_campaign, tab_vault, tab_gepa = st.tabs(
        [
            "Content Studio",
            "Weekly Campaign",
            "Brand & Fact Vault",
            "Train My Voice (GEPA)",
        ]
    )

    with tab_campaign:
        campaign_trigger, campaign_load = render_campaign_generator_tab(
            active_platforms=active_platforms,
            default_platform_id=active_platform.id,
            campaign_plan=st.session_state.get("campaign_plan"),
            banned_phrases=banned_phrases,
            register_pack=active_register_pack,
            warmth_level=warmth_level,
            language=output_language,
        )
        if campaign_trigger is not None:
            brief_txt, camp_pid, chosen_angles = campaign_trigger
            camp_prof = get_platform_profile(camp_pid)
            with st.spinner(
                f"Generating {len(chosen_angles)}-angle weekly campaign for {camp_prof.short_label}..."
            ):
                try:
                    gen_lm = get_dspy_lm(
                        gen_model, use_cache=st.session_state.use_cache
                    )
                    adapter = get_dspy_adapter(adapter_key)
                    camp_gen = MultiAngleCampaignGeneratorModule()
                    if active_compiled_voice and voice_strategy in ("gepa", "hybrid"):
                        apply_compiled_profile_to_module(
                            camp_gen,
                            camp_prof.id,
                            workspace_id=active_workspace.id,
                        )
                    camp_style_examples = parse_style_examples_text(
                        st.session_state.style_examples_text
                    )
                    if voice_strategy in ("dynamic_few_shot", "hybrid"):
                        camp_style_examples = (
                            retrieve_dynamic_few_shot_winners(
                                query_text=brief_txt,
                                history_records=st.session_state.optimization_history,
                                platform_id=camp_prof.id,
                                top_k=3,
                                register_pack=active_register_pack,
                            )
                            + camp_style_examples
                        )
                    with dspy.context(lm=gen_lm, adapter=adapter, track_usage=True):
                        plan = camp_gen(
                            source_brief=brief_txt,
                            platform=camp_prof,
                            persona=active_persona,
                            angle_ids=chosen_angles,
                            language=output_language,
                            arabic_dialect=arabic_dialect,
                            style_examples=camp_style_examples,
                            fact_vault_text=fact_vault_text,
                            banned_phrases=banned_phrases,
                            target_parts=st.session_state.thread_length,
                            pricing_map=pricing_map,
                            register_pack=active_register_pack,
                            workspace_glossary=workspace_glossary,
                            warmth_level=warmth_level,
                        )
                    st.session_state.campaign_plan = plan
                    st.rerun()
                except Exception as exc:
                    st.error(f"Weekly campaign generation failed: {exc}")

        if campaign_load is not None:
            target_pid, drafted_content = campaign_load
            st.session_state.platform_id = target_pid
            _persist_current_settings(platform_id=target_pid)
            SessionStateManager.reset_optimization_state()
            st.session_state.best_content = drafted_content
            st.session_state.candidate_content = drafted_content
            st.session_state.optimizing_text = (
                st.session_state.campaign_plan.source_brief
                if st.session_state.get("campaign_plan")
                else ""
            )
            st.session_state._pending_input = st.session_state.optimizing_text
            st.session_state.steer_notice = (
                "Loaded campaign angle into Content Studio Preview. You can now edit, steer, or Cascade it."
            )
            st.rerun()

    with tab_vault:
        render_fact_vault_tab(
            workspace=active_workspace,
            facts=workspace_facts,
            glossary_entries=workspace_glossary,
            register_pack=active_register_pack,
        )

    with tab_gepa:
        newly_bound_pack_id = render_personal_pack_extractor_panel(
            workspace=active_workspace,
            gen_model=gen_model,
            adapter_key=adapter_key,
            active_platform_id=active_platform.id,
        )
        if newly_bound_pack_id:
            st.session_state.register_pack_id = newly_bound_pack_id
            st.session_state["_pending_register_pack_id"] = newly_bound_pack_id
            bound_pack_obj = get_register_pack(newly_bound_pack_id)
            next_dialect = (
                bound_pack_obj.dialect
                if bound_pack_obj and bound_pack_obj.dialect in ARABIC_DIALECT_PRESETS
                else arabic_dialect
            )
            st.session_state.arabic_dialect = next_dialect
            upsert_workspace(
                active_workspace.model_copy(
                    update={
                        "default_register_pack": newly_bound_pack_id,
                        "default_dialect": next_dialect,
                    }
                )
            )
            _persist_current_settings(
                register_pack_id=newly_bound_pack_id,
                arabic_dialect=next_dialect,
            )
            st.rerun()

        render_gepa_trainer_tab(
            available_models=available_models,
            gen_model=gen_model,
            eval_model=eval_model,
            adapter_key=adapter_key,
            active_platforms=active_platforms,
            persona=active_persona,
            language=output_language,
            arabic_dialect=arabic_dialect,
            workspace_id=active_workspace.id,
            fact_vault_text=fact_vault_text,
            banned_phrases=banned_phrases,
        )

    with tab_opt:
        active_categories = st.session_state.platform_categories.get(
            active_platform.id, active_platform.default_categories
        )

        # Auto-Voice Nudge: quiet refresh prompt when 5+ new real winners accumulate
        ws_voice_profiles = list_voice_profile_records(
            workspace_id=active_workspace.id,
            platform_id=active_platform.id,
        )
        voice_nudge = compute_voice_nudge_status(
            workspace_id=active_workspace.id,
            platform_id=active_platform.id,
            history_records=st.session_state.optimization_history,
            voice_profiles=ws_voice_profiles,
        )
        nudge_action = render_voice_nudge_banner(voice_nudge, active_platform)
        if nudge_action == "dismiss":
            st.rerun()
        elif nudge_action == "refresh":
            gepa_ok, _ = is_gepa_available()
            if voice_strategy in ("gepa", "hybrid") and gepa_ok:
                with st.spinner(
                    f"Refreshing GEPA voice profile for {active_platform.short_label}..."
                ):
                    try:
                        ds = build_gepa_dataset(
                            platform_id=active_platform.id,
                            history_records=st.session_state.optimization_history,
                            custom_examples_text="",
                            categories=active_categories,
                            persona=active_persona,
                            language=output_language,
                            arabic_dialect=arabic_dialect,
                            fact_vault_text=fact_vault_text,
                        )
                        if len(ds) >= 2:
                            g_lm = get_dspy_lm(
                                gen_model, use_cache=st.session_state.use_cache
                            )
                            e_lm = get_evaluator_lm(
                                eval_model, use_cache=st.session_state.use_cache
                            )
                            r_lm = get_dspy_lm(
                                gen_model, temperature=0.8, use_cache=False
                            )
                            p_info, _ = compile_voice_with_gepa(
                                platform_id=active_platform.id,
                                trainset=ds,
                                categories=active_categories,
                                generator_lm=g_lm,
                                evaluator_lm=e_lm,
                                reflection_lm=r_lm,
                                adapter=get_dspy_adapter(adapter_key),
                                max_metric_calls=GEPA_DEFAULT_BUDGET,
                                workspace_id=active_workspace.id,
                                banned_phrases=banned_phrases,
                            )
                            upsert_voice_profile_record(
                                VoiceProfileRecord(
                                    workspace_id=active_workspace.id,
                                    platform_id=active_platform.id,
                                    dialect=arabic_dialect,
                                    strategy="gepa",
                                    artifact_path=p_info.path,
                                    val_metrics={
                                        "baseline_val_score": p_info.baseline_val_score,
                                        "best_val_score": p_info.best_val_score,
                                        "eval_split_label": p_info.eval_split_label,
                                    },
                                    trained_on_count=voice_nudge.total_winners,
                                    updated_at=p_info.saved_at,
                                )
                            )
                            st.session_state.steer_notice = (
                                f"Refreshed GEPA voice profile from {voice_nudge.total_winners} winners."
                            )
                        else:
                            st.session_state.last_error = (
                                "Need at least 2 examples to compile a GEPA profile."
                            )
                    except Exception as e:
                        st.session_state.last_error = (
                            f"Auto-voice refresh failed: {str(e)}"
                        )
            else:
                upsert_voice_profile_record(
                    VoiceProfileRecord(
                        workspace_id=active_workspace.id,
                        platform_id=active_platform.id,
                        dialect=arabic_dialect,
                        strategy="dynamic_few_shot",
                        artifact_path="sqlite://dynamic_few_shot",
                        val_metrics={"source_winners": voice_nudge.total_winners},
                        trained_on_count=voice_nudge.total_winners,
                    )
                )
                st.session_state.steer_notice = (
                    f"Voice snapshot refreshed with {voice_nudge.total_winners} real winners "
                    "(Dynamic Few-Shot active)."
                )
            st.rerun()

        # Apply pending input transfer (e.g. from Cascade 'Deep Optimize' or Ingest) BEFORE text_area renders
        if st.session_state.get("_pending_input") is not None:
            st.session_state.main_text_input = st.session_state._pending_input
            st.session_state._pending_input = None

        # Zero-Friction Content Ingest panel (URL / Obsidian .md / PDF -> Studio or Campaign or Fact Vault)
        ingest_for_studio, ingest_for_campaign = render_ingest_panel(
            workspace=active_workspace,
            gen_model=gen_model,
            adapter_key=adapter_key,
            pricing_map=pricing_map,
        )
        if ingest_for_studio:
            st.session_state._pending_input = ingest_for_studio
            st.session_state.steer_notice = "Loaded imported brief into the Studio composer."
            st.rerun()
        if ingest_for_campaign:
            st.session_state._pending_campaign_brief = ingest_for_campaign
            st.session_state.steer_notice = (
                "Sent imported brief to the Weekly Campaign tab."
            )
            st.rerun()

        if (
            st.session_state.get("last_error")
            and not st.session_state.optimization_running
        ):
            st.error(st.session_state.last_error)

        if (
            st.session_state.get("steer_notice")
            and not st.session_state.optimization_running
        ):
            st.success(st.session_state.steer_notice)

        # Composer Section (full breathing room, single clean workspace column)
        def on_history_select() -> None:
            if st.session_state.history_selector:
                st.session_state.main_text_input = st.session_state.history_selector
                st.session_state.history_selector = ""

        if st.session_state.input_history:

            def format_history_option(x: str) -> str:
                if x == "":
                    return "Load a recent note..."
                idx = (
                    st.session_state.input_history.index(x)
                    if x in st.session_state.input_history
                    else -1
                )
                prefix = (
                    HISTORY_RECENT_INDICATOR if 0 <= idx < HISTORY_RECENT_COUNT else ""
                )
                truncated = (
                    x[:HISTORY_TRUNCATE_LENGTH] + "..."
                    if len(x) > HISTORY_TRUNCATE_LENGTH
                    else x
                )
                return f"{prefix}{truncated}"

            st.selectbox(
                "Recent inputs",
                options=[""] + st.session_state.input_history,
                format_func=format_history_option,
                key="history_selector",
                on_change=on_history_select,
            )

        input_text = st.text_area(
            f"Idea, raw notes, or draft for {active_platform.name}",
            placeholder="Paste rough notes, a technical insight, a product offer, or a draft post (English or Arabic)...",
            height=INPUT_HEIGHT,
            key="main_text_input",
        )

        opt_row_l, opt_row_r = st.columns([2, 2])
        with opt_row_l:
            polish_draft = st.checkbox(
                "✨ Polish existing draft (keep as baseline contender)",
                value=bool(st.session_state.get("polish_draft", False)),
                key="polish_draft",
                help="Enable only when the input above is already a finished post you want refined rather than raw notes.",
            )
        with opt_row_r:
            with st.expander("Style examples (optional)", expanded=False):
                st.text_area(
                    "Paste 2 to 3 of your best past posts separated by a line with ---",
                    placeholder="Example post 1...\n\n---\n\nExample post 2...",
                    height=110,
                    key="style_examples_text",
                )

        can_start = (
            bool(input_text.strip())
            and len(active_categories) > 0
            and not st.session_state.optimization_running
        )

        if is_lab:
            btn_col1, btn_col2, btn_col3 = st.columns([2.4, 1.3, 1.3])
        else:
            btn_col1, btn_col2 = st.columns([3, 1.5])
            btn_col3 = None

        action_label = (
            f"▶ Generate {active_platform.short_label}"
            if optimization_strategy == "pairwise" and active_platform.kind == "single"
            else f"▶ Optimize {active_platform.short_label}"
        )
        with btn_col1:
            start_clicked = st.button(
                action_label,
                type="primary",
                width="stretch",
                disabled=not can_start,
            )
        with btn_col2:
            route_clicked = st.button(
                "🧭 Smart Route",
                width="stretch",
                disabled=not bool(input_text.strip())
                or st.session_state.optimization_running,
                help="Suggests the best Anchor platform and Cascade targets in 1 fast call.",
            )
        rerun_clicked = False
        if btn_col3 is not None:
            with btn_col3:
                rerun_clicked = st.button(
                    "🔄 Fresh seed", width="stretch", disabled=not can_start
                )

        # Handle Smart Route click
        if route_clicked and input_text.strip():
            with st.spinner("Analyzing idea and recommending best platforms..."):
                try:
                    router_lm = get_evaluator_lm(
                        eval_model, use_cache=st.session_state.use_cache
                    )
                    adapter = get_dspy_adapter(adapter_key)
                    router = ContentRouterModule()
                    with dspy.context(lm=router_lm, adapter=adapter, track_usage=True):
                        rec = router(
                            input_text=input_text.strip(),
                            active_platform_ids=active_platforms,
                            persona=active_persona,
                        )
                    st.session_state.route_recommendation = rec
                    st.rerun()
                except Exception as e:
                    st.error(f"Smart Route failed: {str(e)}")

        # Show Smart Route recommendation banner if present
        switched_anchor = render_route_recommendation(
            st.session_state.route_recommendation
        )
        if switched_anchor and switched_anchor in active_platforms:
            st.session_state.platform_id = switched_anchor
            if st.session_state.route_recommendation:
                st.session_state.thread_length = (
                    st.session_state.route_recommendation.suggested_parts
                )
            _persist_current_settings(platform_id=switched_anchor)
            SessionStateManager.reset_optimization_state()
            st.rerun()

        if (
            st.session_state.completion_message
            and not st.session_state.optimization_running
        ):
            st.success(st.session_state.completion_message)

        if is_lab and (
            st.session_state.iteration_count > 0
            or st.session_state.run_token_usage.total_tokens > 0
        ):
            render_telemetry_strip(
                iteration_count=st.session_state.iteration_count,
                best_score=st.session_state.best_score,
                no_improvement_count=st.session_state.no_improvement_count,
                patience=patience,
                last_temp=st.session_state.last_temperature,
                token_usage=st.session_state.run_token_usage,
            )

        progress_placeholder = st.empty()
        status_placeholder = st.empty()
        live_preview_placeholder = st.empty()

        # Wide Tabbed Studio Workspace below Composer
        if not st.session_state.optimization_running:
            has_output = (
                bool(st.session_state.best_content)
                if isinstance(st.session_state.best_content, list)
                else bool(str(st.session_state.best_content or "").strip())
            )
            if has_output or st.session_state.scores_history or st.session_state.cascade_drafts:
                t_prev, t_crit, t_diff, t_casc = st.tabs(
                    ["👁️ Preview", "📊 Judge Critique", "🔍 Diff & Score", "⚡ Cascade"]
                )

                with t_prev:
                    edited_content, switched_angle_idx, steer_preset_id = (
                        render_preview_workspace(
                            best_content=st.session_state.best_content,
                            platform=active_platform,
                            add_numbering=st.session_state.add_numbering,
                            target_tweet_index=st.session_state.target_tweet_index,
                            parallel_candidates=st.session_state.parallel_candidates,
                            selected_angle_index=st.session_state.selected_angle_index,
                            steer_disabled=st.session_state.optimization_running,
                            banned_phrases=banned_phrases,
                            register_pack=active_register_pack,
                            warmth_level=warmth_level,
                            language=output_language,
                        )
                    )

                    # Apply inline manual edit immediately -> live source of truth for Cascade, Diff & SQLite
                    if edited_content is not None:
                        st.session_state.best_content = edited_content
                        st.session_state.editing_anchor = False
                        if st.session_state.get("current_run_id"):
                            update_run_feedback(
                                run_id=int(st.session_state.current_run_id),
                                human_final_output=edited_content,
                            )
                            st.session_state.optimization_history = (
                                load_optimization_history(
                                    workspace_id=active_workspace.id
                                )
                            )
                        st.session_state.steer_notice = (
                            "Saved manual edits to SQLite. Cascade, Diff, and Voice Learning now use your edited version."
                        )
                        st.rerun()

                    render_run_outcome_bar(
                        run_id=st.session_state.get("current_run_id"),
                        records=st.session_state.optimization_history,
                        workspace_id=active_workspace.id,
                    )

                    # Switch active angle in 1 click without calling any LLM
                    if switched_angle_idx is not None:
                        valid_angles = [
                            c
                            for c in (st.session_state.parallel_candidates or [])
                            if c.get("draft") and c.get("valid", "yes") == "yes"
                        ]
                        if 0 <= switched_angle_idx < len(valid_angles):
                            st.session_state.selected_angle_index = switched_angle_idx
                            st.session_state.best_content = valid_angles[
                                switched_angle_idx
                            ]["draft"]
                            st.session_state.steer_notice = (
                                f"Switched preview to Angle #{switched_angle_idx + 1}: "
                                f"{valid_angles[switched_angle_idx].get('angle', '')}"
                            )
                            st.rerun()

                    # Execute 1-click Surgical Steering Chip (including deterministic Lock Hook)
                    if steer_preset_id is not None and isinstance(
                        st.session_state.best_content, str
                    ):
                        preset = get_steering_preset(steer_preset_id)
                        with st.spinner(f"Applying {preset.label}..."):
                            try:
                                steer_lm = get_dspy_lm(
                                    gen_model, use_cache=st.session_state.use_cache
                                )
                                adapter = get_dspy_adapter(adapter_key)
                                steer_lang = preset.force_language or output_language
                                steer_dialect = preset.force_dialect or arabic_dialect
                                steer_ctx = build_platform_context_note(
                                    active_platform,
                                    active_persona,
                                    language=steer_lang,
                                    arabic_dialect=steer_dialect,
                                    fact_vault_text=fact_vault_text,
                                    register_pack=active_register_pack,
                                    input_text=st.session_state.optimizing_text
                                    or input_text.strip(),
                                    workspace_glossary=workspace_glossary,
                                    warmth_level=warmth_level,
                                )
                                locked_prefix = (
                                    extract_first_line_hook(
                                        st.session_state.best_content
                                    )
                                    if preset.lock_first_line
                                    else ""
                                )
                                steerer = SurgicalPostSteererModule(
                                    platform=active_platform
                                )
                                if active_compiled_voice and voice_strategy in (
                                    "gepa",
                                    "hybrid",
                                ):
                                    apply_compiled_profile_to_module(
                                        steerer,
                                        active_platform.id,
                                        workspace_id=active_workspace.id,
                                    )
                                style_examples = parse_style_examples_text(
                                    st.session_state.style_examples_text
                                )
                                if voice_strategy in ("dynamic_few_shot", "hybrid"):
                                    dyn_winners = retrieve_dynamic_few_shot_winners(
                                        query_text=st.session_state.optimizing_text
                                        or input_text.strip(),
                                        history_records=st.session_state.optimization_history,
                                        platform_id=active_platform.id,
                                        top_k=3,
                                        register_pack=active_register_pack,
                                    )
                                    style_examples = dyn_winners + style_examples
                                snap = snapshot_lm_history(steer_lm)
                                with dspy.context(
                                    lm=steer_lm, adapter=adapter, track_usage=True
                                ):
                                    res = steerer(
                                        original_concept=st.session_state.optimizing_text
                                        or input_text.strip(),
                                        current_post=st.session_state.best_content,
                                        steering_instruction=preset.instruction,
                                        platform_context=steer_ctx,
                                        style_examples=style_examples,
                                        locked_prefix=locked_prefix,
                                        banned_phrases=banned_phrases,
                                        register_pack=active_register_pack,
                                        warmth_level=warmth_level,
                                        language=steer_lang,
                                    )
                                steer_usage = collect_lm_history_usage(
                                    snap,
                                    steer_lm,
                                    fallback_usage=res.usage,
                                    pricing_map=pricing_map,
                                )
                                st.session_state.best_content = res.content
                                st.session_state.run_token_usage = (
                                    st.session_state.run_token_usage + steer_usage
                                )
                                st.session_state.last_error = ""
                                lock_note = (
                                    " (first line locked verbatim)"
                                    if locked_prefix
                                    else ""
                                )
                                st.session_state.steer_notice = (
                                    f"Applied {preset.label}{lock_note} | "
                                    f"Usage: {steer_usage.formatted_summary()}"
                                )
                                st.rerun()
                            except Exception as e:
                                st.session_state.last_error = (
                                    f"Steering ({preset.label}) failed: {str(e)}"
                                )
                                st.rerun()

                with t_crit:
                    latest_eval = (
                        st.session_state.scores_history[-1]
                        if st.session_state.scores_history
                        else None
                    )
                    render_judge_critique_tab(
                        latest_evaluation=latest_eval,
                        matchups=st.session_state.pairwise_matchups,
                        item_label=active_platform.item_label,
                        best_content=st.session_state.best_content,
                        candidate_content=st.session_state.candidate_content,
                        platform=active_platform,
                        target_tweet_index=st.session_state.target_tweet_index,
                    )
                    if is_lab:
                        render_inspector_panels(
                            st.session_state.generator_inputs,
                            st.session_state.evaluator_inputs,
                        )

                with t_diff:
                    render_diff_and_score_tab(
                        original_text=st.session_state.optimizing_text,
                        best_content=st.session_state.best_content,
                        scores_history=st.session_state.scores_history,
                    )

                with t_casc:
                    cascade_trigger, deep_opt_trigger = render_cascade_section(
                        anchor_platform=active_platform,
                        best_content=st.session_state.best_content,
                        active_platforms=active_platforms,
                        cascade_drafts=st.session_state.cascade_drafts,
                        cascade_usage=st.session_state.cascade_usage,
                    )

                    if cascade_trigger is not None:
                        target_ids, cascade_lang = cascade_trigger
                        with st.spinner(
                            f"Generating parallel drafts for {len(target_ids)} platform(s)..."
                        ):
                            try:
                                gen_lm = get_dspy_lm(
                                    gen_model, use_cache=st.session_state.use_cache
                                )
                                adapter = get_dspy_adapter(adapter_key)
                                repurposer = CascadeRepurposerModule()
                                style_examples = parse_style_examples_text(
                                    st.session_state.style_examples_text
                                )
                                snap = snapshot_lm_history(gen_lm)
                                with dspy.context(
                                    lm=gen_lm, adapter=adapter, track_usage=True
                                ):
                                    drafts = repurposer(
                                        original_concept=st.session_state.optimizing_text
                                        or input_text.strip(),
                                        source_platform=active_platform,
                                        anchor_content=st.session_state.best_content,
                                        target_platform_ids=target_ids,
                                        persona=active_persona,
                                        language=cascade_lang,
                                        arabic_dialect=arabic_dialect,
                                        style_examples=style_examples,
                                        target_parts=st.session_state.thread_length,
                                        fact_vault_text=fact_vault_text,
                                        banned_phrases=banned_phrases,
                                        register_pack=active_register_pack,
                                        workspace_glossary=workspace_glossary,
                                        warmth_level=warmth_level,
                                    )
                                usage = collect_lm_history_usage(
                                    snap,
                                    gen_lm,
                                    fallback_usage=repurposer.last_usage,
                                    pricing_map=pricing_map,
                                )
                                st.session_state.cascade_drafts = drafts
                                st.session_state.cascade_usage = usage
                                if st.session_state.get("current_run_id"):
                                    save_cascade_outputs_for_run(
                                        int(st.session_state.current_run_id), drafts
                                    )
                                st.rerun()
                            except Exception as e:
                                st.error(f"Cascade repurposing failed: {str(e)}")

                    if deep_opt_trigger is not None:
                        target_pid, drafted_content = deep_opt_trigger
                        seed_text = (
                            "\n\n".join(drafted_content)
                            if isinstance(drafted_content, list)
                            else str(drafted_content)
                        )
                        st.session_state.platform_id = target_pid
                        st.session_state._pending_input = seed_text
                        _persist_current_settings(platform_id=target_pid)
                        SessionStateManager.reset_optimization_state()
                        SessionStateManager.update(
                            optimizing_text=seed_text.strip(),
                            optimization_running=True,
                        )
                        st.rerun()

        if start_clicked or rerun_clicked:
            if rerun_clicked:
                st.session_state.run_seed += 1

            st.session_state.input_history = add_to_input_history(
                st.session_state.input_history, input_text
            )
            save_input_history(
                st.session_state.input_history,
                workspace_id=active_workspace.id,
            )

            SessionStateManager.reset_optimization_state()
            SessionStateManager.update(
                optimizing_text=input_text.strip(),
                optimization_running=True,
            )
            st.rerun()

        if st.session_state.optimization_running and st.session_state.optimizing_text:
            generator_lm = get_dspy_lm(gen_model, use_cache=st.session_state.use_cache)
            evaluator_lm = get_evaluator_lm(
                eval_model, use_cache=st.session_state.use_cache
            )
            adapter = get_dspy_adapter(adapter_key)
            style_examples = parse_style_examples_text(
                st.session_state.style_examples_text
            )
            use_gepa_now = active_compiled_voice and voice_strategy in (
                "gepa",
                "hybrid",
            )
            if voice_strategy in ("dynamic_few_shot", "hybrid"):
                dyn_winners = retrieve_dynamic_few_shot_winners(
                    query_text=st.session_state.optimizing_text,
                    history_records=st.session_state.optimization_history,
                    platform_id=active_platform.id,
                    top_k=3,
                    register_pack=active_register_pack,
                )
                style_examples = dyn_winners + style_examples

            platform_ctx = build_platform_context_note(
                active_platform,
                active_persona,
                language=output_language,
                arabic_dialect=arabic_dialect,
                fact_vault_text=fact_vault_text,
                register_pack=active_register_pack,
                input_text=st.session_state.optimizing_text,
                workspace_glossary=workspace_glossary,
                warmth_level=warmth_level,
            )
            compiled_loaded = False

            angle_explorer = ParallelAngleExplorerModule() if use_parallel else None
            if angle_explorer is not None and use_gepa_now:
                if apply_compiled_profile_to_module(
                    angle_explorer,
                    active_platform.id,
                    workspace_id=active_workspace.id,
                ):
                    compiled_loaded = True

            if active_platform.kind == "multi":
                drafter_mod = ThreadDrafterModule(platform=active_platform)
                refiner_mod = SurgicalTweetRefinerModule(platform=active_platform)
                if use_gepa_now:
                    d_ok = apply_compiled_profile_to_module(
                        drafter_mod,
                        active_platform.id,
                        workspace_id=active_workspace.id,
                    )
                    r_ok = apply_compiled_profile_to_module(
                        refiner_mod,
                        active_platform.id,
                        workspace_id=active_workspace.id,
                    )
                    compiled_loaded = compiled_loaded or d_ok or r_ok
                optimizer = SurgicalThreadOptimizer(
                    outliner=ThreadOutlineModule(),
                    drafter=drafter_mod,
                    refiner=refiner_mod,
                    evaluator=ThreadEvaluatorModule(),
                    categories=active_categories,
                    generator_lm=generator_lm,
                    evaluator_lm=evaluator_lm,
                    platform=active_platform,
                    platform_context=platform_ctx,
                    adapter=adapter,
                    angle_explorer=angle_explorer,
                    target_length=st.session_state.thread_length,
                    max_iterations=iterations,
                    patience=patience,
                    style_examples=style_examples,
                    run_seed=st.session_state.run_seed,
                    reserve_numbering=st.session_state.add_numbering,
                    enable_streaming=enable_streaming,
                    banned_phrases=banned_phrases,
                    pricing_map=pricing_map,
                    register_pack=active_register_pack,
                    warmth_level=warmth_level,
                    language=output_language,
                )
            elif optimization_strategy == "pairwise":
                pairwise_explorer = ParallelAngleExplorerModule()
                if use_gepa_now:
                    compiled_loaded = apply_compiled_profile_to_module(
                        pairwise_explorer,
                        active_platform.id,
                        workspace_id=active_workspace.id,
                    )
                optimizer = PairwiseTournamentOptimizer(
                    angle_explorer=pairwise_explorer,
                    pairwise_judge=PairwiseJudgeModule(),
                    evaluator=TweetEvaluatorModule(),
                    categories=active_categories,
                    generator_lm=generator_lm,
                    evaluator_lm=evaluator_lm,
                    platform=active_platform,
                    platform_context=platform_ctx,
                    adapter=adapter,
                    style_examples=style_examples,
                    run_seed=st.session_state.run_seed,
                    polish_draft=polish_draft,
                    banned_phrases=banned_phrases,
                    pricing_map=pricing_map,
                    register_pack=active_register_pack,
                    warmth_level=warmth_level,
                    language=output_language,
                )
            else:
                gen_mod = TweetGeneratorModule(platform=active_platform)
                if use_gepa_now:
                    compiled_loaded = (
                        apply_compiled_profile_to_module(
                            gen_mod,
                            active_platform.id,
                            workspace_id=active_workspace.id,
                        )
                        or compiled_loaded
                    )
                optimizer = HillClimbingOptimizer(
                    generator=gen_mod,
                    evaluator=TweetEvaluatorModule(),
                    categories=active_categories,
                    generator_lm=generator_lm,
                    evaluator_lm=evaluator_lm,
                    platform=active_platform,
                    platform_context=platform_ctx,
                    adapter=adapter,
                    angle_explorer=angle_explorer,
                    max_iterations=iterations,
                    patience=patience,
                    style_examples=style_examples,
                    run_seed=st.session_state.run_seed,
                    enable_streaming=enable_streaming,
                    polish_draft=polish_draft,
                    banned_phrases=banned_phrases,
                    pricing_map=pricing_map,
                    register_pack=active_register_pack,
                    warmth_level=warmth_level,
                    language=output_language,
                )

            manager = OptimizationManager(optimizer)
            try:
                manager.run_optimization(
                    input_text=st.session_state.optimizing_text,
                    platform=active_platform,
                    iterations=iterations,
                    patience=patience,
                    progress_placeholder=progress_placeholder,
                    status_placeholder=status_placeholder,
                    live_preview_placeholder=live_preview_placeholder,
                    used_compiled_voice=compiled_loaded,
                )
            except Exception as e:
                st.session_state.completion_message = ""
                st.session_state.last_error = f"Optimization failed: {str(e)}"
            finally:
                st.session_state.optimization_running = False
                st.session_state.stop_requested = False
                st.rerun()

        render_saved_results_history(
            st.session_state.optimization_history,
            export_json_str=export_database_json(),
            workspace_id=active_workspace.id,
        )


if __name__ == "__main__":
    main()
