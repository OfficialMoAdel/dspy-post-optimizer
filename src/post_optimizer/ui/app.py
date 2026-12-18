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
from dotenv import load_dotenv

from post_optimizer.constants import (
    ENV_FILE,
    HISTORY_RECENT_COUNT,
    HISTORY_RECENT_INDICATOR,
    HISTORY_TRUNCATE_LENGTH,
    INPUT_HEIGHT,
    LANGUAGE_OPTIONS,
    MAX_THREAD_LENGTH,
    MIN_THREAD_LENGTH,
    PAGE_LAYOUT,
    PAGE_TITLE,
)
from post_optimizer.core.angles import (
    PairwiseJudgeModule,
    PairwiseTournamentOptimizer,
    ParallelAngleExplorerModule,
)
from post_optimizer.core.cascade import CascadeRepurposerModule
from post_optimizer.core.evaluator import ThreadEvaluatorModule, TweetEvaluatorModule
from post_optimizer.core.gepa_trainer import (
    apply_compiled_profile_to_module,
)
from post_optimizer.core.hill_climbing import (
    HillClimbingOptimizer,
    SurgicalThreadOptimizer,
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
from post_optimizer.helpers import (
    build_settings_dict,
    collect_lm_history_usage,
    parse_style_examples_text,
    snapshot_lm_history,
)
from post_optimizer.lm_factory import (
    get_available_adapters,
    get_dspy_adapter,
)
from post_optimizer.models import ModelPricing
from post_optimizer.platforms import (
    ARABIC_DIALECT_PRESETS,
    PERSONA_PRESETS,
    PLATFORM_PROFILES,
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
    get_steering_preset,
)
from post_optimizer.ui.cache import (
    cached_get_profile_info,
    cached_openrouter_catalog,
    get_cached_dspy_lm,
    get_cached_evaluator_lm,
)
from post_optimizer.ui.optimization_manager import OptimizationManager
from post_optimizer.ui.session_state_manager import SessionStateManager
from post_optimizer.ui.ui_components import (
    render_cascade_section,
    render_category_management,
    render_custom_css,
    render_diff_and_score_tab,
    render_gepa_trainer_tab,
    render_inspector_panels,
    render_judge_critique_tab,
    render_main_header,
    render_preview_workspace,
    render_route_recommendation,
    render_saved_results_history,
    render_telemetry_strip,
)
from post_optimizer.utils import (
    add_to_input_history,
    initialize_dspy,
    load_all_platform_categories,
    load_input_history,
    load_optimization_history,
    load_settings,
    save_input_history,
    save_settings,
)

load_dotenv(ENV_FILE)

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


st.set_page_config(page_title=PAGE_TITLE, layout=PAGE_LAYOUT)
render_custom_css()


def initialize_session_state() -> None:
    settings = load_settings()
    platform_categories = load_all_platform_categories()
    input_history = load_input_history()
    opt_history = load_optimization_history()
    SessionStateManager.initialize(
        platform_categories=platform_categories,
        input_history=input_history,
        optimization_history=opt_history,
        settings=settings,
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
    )
    save_settings(payload)


def render_sidebar_configuration() -> tuple:
    with st.sidebar:
        is_lab = st.session_state.studio_mode == "lab"
        st.header("Studio setup" if not is_lab else "DSPy Lab setup")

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

        # Default technical values from session state (preserved cleanly in Creator Mode)
        free_only = bool(st.session_state.free_models_only)
        new_gen_model = st.session_state.selected_model
        new_eval_model = st.session_state.evaluator_model
        new_adapter = st.session_state.adapter
        new_strategy = st.session_state.optimization_strategy
        use_parallel = bool(st.session_state.use_parallel_angles)
        enable_streaming = bool(st.session_state.enable_streaming)
        use_compiled_voice = bool(st.session_state.use_compiled_voice)
        use_cache = bool(st.session_state.use_cache)
        iterations = int(st.session_state.iterations)
        patience = int(st.session_state.patience)

        profile_info = cached_get_profile_info(active_platform.id)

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
            render_category_management(active_platform)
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
            or new_studio_mode != st.session_state.studio_mode
        )
        if changed:
            SessionStateManager.update(
                selected_model=new_gen_model,
                evaluator_model=new_eval_model,
                free_models_only=free_only,
                adapter=new_adapter,
                optimization_strategy=new_strategy,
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
                studio_mode=new_studio_mode,
            )
            _persist_current_settings()
            if new_studio_mode != ("lab" if is_lab else "creator"):
                st.rerun()

    return (
        available_models,
        pricing_map,
        active_platform,
        new_active,
        get_persona_preset(new_persona_id),
        new_language,
        new_dialect,
        new_studio_mode,
        new_strategy,
        new_gen_model,
        new_eval_model,
        new_adapter,
        use_parallel,
        enable_streaming,
        use_compiled_voice and profile_info.exists,
        iterations,
        patience,
    )


def main() -> None:
    initialize_session_state()

    (
        available_models,
        pricing_map,
        active_platform,
        active_platforms,
        active_persona,
        output_language,
        arabic_dialect,
        studio_mode,
        optimization_strategy,
        gen_model,
        eval_model,
        adapter_key,
        use_parallel,
        enable_streaming,
        active_compiled_voice,
        iterations,
        patience,
    ) = render_sidebar_configuration()

    is_lab = studio_mode == "lab"
    render_main_header(studio_mode=studio_mode)

    try:
        initialize_dspy(gen_model, st.session_state.use_cache, adapter_key=adapter_key)
    except Exception as e:
        st.error(f"Failed to initialize DSPy: {str(e)}")
        return

    tab_opt, tab_gepa = st.tabs(["Content Studio", "Train My Voice (GEPA)"])

    with tab_gepa:
        render_gepa_trainer_tab(
            available_models=available_models,
            gen_model=gen_model,
            eval_model=eval_model,
            adapter_key=adapter_key,
            active_platforms=active_platforms,
            persona=active_persona,
            language=output_language,
            arabic_dialect=arabic_dialect,
        )

    with tab_opt:
        active_categories = st.session_state.platform_categories.get(
            active_platform.id, active_platform.default_categories
        )

        # Apply pending input transfer (e.g. from Cascade 'Deep Optimize') BEFORE text_area renders
        if st.session_state.get("_pending_input") is not None:
            st.session_state.main_text_input = st.session_state._pending_input
            st.session_state._pending_input = None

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
                        )
                    )

                    # Apply inline manual edit immediately -> live source of truth for Cascade & Diff
                    if edited_content is not None:
                        st.session_state.best_content = edited_content
                        st.session_state.editing_anchor = False
                        st.session_state.steer_notice = (
                            "Saved manual edits. Cascade and Diff now use your edited version."
                        )
                        st.rerun()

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
                                style_examples = parse_style_examples_text(
                                    st.session_state.style_examples_text
                                )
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
                                    )
                                usage = collect_lm_history_usage(
                                    snap,
                                    gen_lm,
                                    fallback_usage=repurposer.last_usage,
                                    pricing_map=pricing_map,
                                )
                                st.session_state.cascade_drafts = drafts
                                st.session_state.cascade_usage = usage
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
            save_input_history(st.session_state.input_history)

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
            angle_explorer = ParallelAngleExplorerModule() if use_parallel else None
            style_examples = parse_style_examples_text(
                st.session_state.style_examples_text
            )
            platform_ctx = build_platform_context_note(
                active_platform,
                active_persona,
                language=output_language,
                arabic_dialect=arabic_dialect,
            )
            compiled_loaded = False

            if active_platform.kind == "multi":
                refiner_mod = SurgicalTweetRefinerModule(platform=active_platform)
                if active_compiled_voice:
                    compiled_loaded = apply_compiled_profile_to_module(
                        refiner_mod, active_platform.id
                    )
                optimizer = SurgicalThreadOptimizer(
                    outliner=ThreadOutlineModule(),
                    drafter=ThreadDrafterModule(platform=active_platform),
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
                    pricing_map=pricing_map,
                )
            elif optimization_strategy == "pairwise":
                optimizer = PairwiseTournamentOptimizer(
                    angle_explorer=ParallelAngleExplorerModule(),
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
                    pricing_map=pricing_map,
                )
            else:
                gen_mod = TweetGeneratorModule(platform=active_platform)
                if active_compiled_voice:
                    compiled_loaded = apply_compiled_profile_to_module(
                        gen_mod, active_platform.id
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
                    pricing_map=pricing_map,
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

        render_saved_results_history(st.session_state.optimization_history)


if __name__ == "__main__":
    main()
