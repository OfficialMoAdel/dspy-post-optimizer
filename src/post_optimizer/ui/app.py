"""
Main Streamlit entry point for DSPy Social Content Optimizer v8 (DSPy 3.5).
Features:
- Multi-Platform Any-to-Any Anchor & Parallel Cascade (X Single/Thread, LinkedIn, Instagram Post/Carousel, Facebook)
- My Active Platforms filter + Voice/Goal Persona Presets + Arabic/English RTL support
- Smart Content Router (1-call recommendation for best Anchor & Cascade platforms)
- Live OpenRouter model catalog + Selectable DSPy 3.5 Adapter + Parallel 3-Angle Opening
- Live Streaming (dspy.streamify) + Accurate LM History Delta Token Counter
- Per-platform GEPA Voice Profile Compiler (`compiled_profiles/`)
"""

import streamlit as st
from dotenv import load_dotenv

from post_optimizer.constants import (
    ENV_FILE,
    HISTORY_RECENT_COUNT,
    HISTORY_RECENT_INDICATOR,
    HISTORY_TRUNCATE_LENGTH,
    INPUT_HEIGHT,
    LANGUAGE_OPTIONS,
    MAIN_COL_INPUT,
    MAIN_COL_STATS,
    MAX_THREAD_LENGTH,
    MIN_THREAD_LENGTH,
    PAGE_LAYOUT,
    PAGE_TITLE,
)
from post_optimizer.core.dspy_modules import (
    CascadeRepurposerModule,
    ContentRouterModule,
    ParallelAngleExplorerModule,
    SurgicalTweetRefinerModule,
    ThreadDrafterModule,
    ThreadEvaluatorModule,
    ThreadOutlineModule,
    TweetEvaluatorModule,
    TweetGeneratorModule,
)
from post_optimizer.core.gepa_trainer import apply_compiled_profile_to_module, get_profile_info
from post_optimizer.core.hill_climbing import HillClimbingOptimizer, SurgicalThreadOptimizer
from post_optimizer.helpers import (
    build_settings_dict,
    collect_lm_history_usage,
    parse_style_examples_text,
    snapshot_lm_history,
)
from post_optimizer.platforms import (
    PERSONA_PRESETS,
    PLATFORM_PROFILES,
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
)
from post_optimizer.ui.optimization_manager import OptimizationManager
from post_optimizer.ui.session_state_manager import SessionStateManager
from post_optimizer.ui.ui_components import (
    render_best_output_display,
    render_cascade_section,
    render_category_management,
    render_custom_css,
    render_gepa_trainer_tab,
    render_inspector_panels,
    render_latest_evaluation,
    render_main_header,
    render_optimization_stats,
    render_parallel_angles_panel,
    render_rejected_candidate,
    render_route_recommendation,
    render_saved_results_history,
    render_score_history,
)
from post_optimizer.utils import (
    add_to_input_history,
    fetch_openrouter_models,
    get_available_adapters,
    get_dspy_adapter,
    get_dspy_lm,
    get_evaluator_lm,
    initialize_dspy,
    load_all_platform_categories,
    load_input_history,
    load_optimization_history,
    load_settings,
    save_input_history,
    save_settings,
)

load_dotenv(ENV_FILE)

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


def render_sidebar_configuration() -> tuple:
    with st.sidebar:
        st.header("Workspace Setup")

        all_pids = list(PLATFORM_PROFILES.keys())
        new_active = st.multiselect(
            "My Active Platforms",
            options=all_pids,
            default=st.session_state.active_platforms,
            format_func=lambda pid: PLATFORM_PROFILES[pid].short_label,
            help="Show only the platforms you actually publish to (e.g., Facebook + Instagram for a local business, or X + LinkedIn for tech).",
        )
        if not new_active:
            new_active = [st.session_state.platform_id]

        current_pid = st.session_state.platform_id
        if current_pid not in new_active:
            current_pid = new_active[0]

        new_platform_id = st.selectbox(
            "Anchor Platform (Optimize First)",
            options=new_active,
            index=new_active.index(current_pid),
            format_func=lambda pid: PLATFORM_PROFILES[pid].name,
        )
        active_platform = get_platform_profile(new_platform_id)

        if new_platform_id != st.session_state.platform_id:
            st.session_state.platform_id = new_platform_id
            st.session_state.active_platforms = new_active
            save_settings(
                build_settings_dict(
                    selected_model=st.session_state.selected_model,
                    evaluator_model=st.session_state.evaluator_model,
                    iterations=int(st.session_state.iterations),
                    patience=int(st.session_state.patience),
                    use_cache=bool(st.session_state.use_cache),
                    adapter=st.session_state.adapter,
                    use_parallel_angles=bool(st.session_state.use_parallel_angles),
                    enable_streaming=bool(st.session_state.enable_streaming),
                    use_compiled_voice=bool(st.session_state.use_compiled_voice),
                    platform_id=new_platform_id,
                    active_platforms=new_active,
                    persona_id=st.session_state.persona_id,
                    language=st.session_state.language,
                    free_models_only=bool(st.session_state.free_models_only),
                )
            )
            SessionStateManager.reset_optimization_state()
            st.rerun()

        if active_platform.kind == "multi":
            st.session_state.thread_length = st.slider(
                f"Target {active_platform.item_label}s Count",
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
            "Voice / Goal Preset",
            options=persona_ids,
            index=persona_ids.index(st.session_state.persona_id)
            if st.session_state.persona_id in persona_ids
            else 0,
            format_func=lambda pid: PERSONA_PRESETS[pid].label,
            help="Tailors tone & CTA style for technical creators, businesses/brands, or educators.",
        )

        lang_labels = list(LANGUAGE_OPTIONS.keys())
        lang_choice = st.selectbox(
            "Output Language",
            options=lang_labels,
            index=_safe_index(st.session_state.language, LANGUAGE_OPTIONS),
        )
        new_language = LANGUAGE_OPTIONS[lang_choice]

        st.divider()
        st.subheader("Model & DSPy 3.5 Settings")

        filter_col, refresh_col = st.columns([3, 1])
        with filter_col:
            prev_free_only = bool(st.session_state.get("free_models_only", True))
            free_only = st.checkbox(
                "🆓 Free models only",
                value=prev_free_only,
                key="free_models_only_checkbox",
            )
        with refresh_col:
            if st.button("🔄", help="Refresh OpenRouter models list"):
                fetch_openrouter_models.clear()
                st.rerun()

        available_models = dict(fetch_openrouter_models(free_only=free_only))
        # Preserve saved models when offline fallback or catalog refresh omits them (unless user explicitly switched filter)
        if free_only == prev_free_only:
            for saved_id in (
                st.session_state.selected_model,
                st.session_state.evaluator_model,
            ):
                if saved_id and saved_id not in available_models.values():
                    available_models[f"{saved_id} (saved)"] = saved_id

        st.caption(
            f"Loaded **{len(available_models)}** OpenRouter models (type to search)."
        )

        model_names = list(available_models.keys())
        gen_name = st.selectbox(
            "Generator Model (adaptive temp)",
            options=model_names,
            index=_safe_index(st.session_state.selected_model, available_models),
        )
        eval_name = st.selectbox(
            "Evaluator Model (temp = 0.0)",
            options=model_names,
            index=_safe_index(st.session_state.evaluator_model, available_models),
        )
        new_gen_model = available_models[gen_name]
        new_eval_model = available_models[eval_name]

        available_adapters = get_available_adapters()
        adapter_names = list(available_adapters.keys())
        adapter_label = st.selectbox(
            "DSPy Adapter",
            options=adapter_names,
            index=_safe_index(st.session_state.adapter, available_adapters),
        )
        new_adapter = available_adapters[adapter_label]

        use_parallel = st.checkbox(
            "⚡ Parallel 3-Angle Opening (MultiChainComparison)",
            value=bool(st.session_state.use_parallel_angles),
        )
        enable_streaming = st.checkbox(
            "📡 Live Streaming (dspy.streamify)",
            value=bool(st.session_state.enable_streaming),
        )

        profile_info = get_profile_info(active_platform.id)
        use_compiled_voice = st.checkbox(
            "🧠 Use Compiled Voice Profile (GEPA)",
            value=bool(st.session_state.use_compiled_voice),
            disabled=not profile_info.exists,
            help=(
                f"Active profile: {profile_info.path}"
                if profile_info.exists
                else f"Train a profile for {active_platform.short_label} in the GEPA tab first."
            ),
        )
        if profile_info.exists and use_compiled_voice:
            st.caption(f"✅ Using GEPA voice (`{profile_info.path}`)")

        use_cache = st.checkbox(
            "Enable DSPy Cache",
            value=st.session_state.use_cache,
        )

        st.divider()
        st.subheader("Optimization Settings")
        iterations = st.number_input(
            "Max Iterations",
            min_value=1,
            max_value=50,
            value=int(st.session_state.iterations),
        )
        patience = st.number_input(
            "Patience (early stop)",
            min_value=1,
            max_value=25,
            value=int(st.session_state.patience),
        )

        if (
            new_gen_model != st.session_state.selected_model
            or new_eval_model != st.session_state.evaluator_model
            or free_only != st.session_state.free_models_only
            or new_adapter != st.session_state.adapter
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
        ):
            SessionStateManager.update(
                selected_model=new_gen_model,
                evaluator_model=new_eval_model,
                free_models_only=free_only,
                adapter=new_adapter,
                use_parallel_angles=use_parallel,
                enable_streaming=enable_streaming,
                use_compiled_voice=use_compiled_voice,
                use_cache=use_cache,
                iterations=int(iterations),
                patience=int(patience),
                platform_id=new_platform_id,
                active_platforms=new_active,
                persona_id=new_persona_id,
                language=new_language,
            )
            save_settings(
                build_settings_dict(
                    selected_model=new_gen_model,
                    evaluator_model=new_eval_model,
                    iterations=int(iterations),
                    patience=int(patience),
                    use_cache=use_cache,
                    adapter=new_adapter,
                    use_parallel_angles=use_parallel,
                    enable_streaming=enable_streaming,
                    use_compiled_voice=use_compiled_voice,
                    platform_id=new_platform_id,
                    active_platforms=new_active,
                    persona_id=new_persona_id,
                    language=new_language,
                    free_models_only=free_only,
                )
            )

        st.divider()
        render_category_management(active_platform)

    return (
        available_models,
        active_platform,
        new_active,
        get_persona_preset(new_persona_id),
        new_language,
        new_gen_model,
        new_eval_model,
        new_adapter,
        use_parallel,
        enable_streaming,
        use_compiled_voice and profile_info.exists,
        int(iterations),
        int(patience),
    )


def main() -> None:
    initialize_session_state()
    render_main_header()

    (
        available_models,
        active_platform,
        active_platforms,
        active_persona,
        output_language,
        gen_model,
        eval_model,
        adapter_key,
        use_parallel,
        enable_streaming,
        active_compiled_voice,
        iterations,
        patience,
    ) = render_sidebar_configuration()

    try:
        initialize_dspy(gen_model, st.session_state.use_cache, adapter_key=adapter_key)
    except Exception as e:
        st.error(f"Failed to initialize DSPy: {str(e)}")
        return

    tab_opt, tab_gepa = st.tabs(["🚀 Content Studio", "🧠 Train My Voice (GEPA)"])

    with tab_gepa:
        render_gepa_trainer_tab(
            available_models=available_models,
            gen_model=gen_model,
            eval_model=eval_model,
            adapter_key=adapter_key,
            active_platforms=active_platforms,
            persona=active_persona,
            language=output_language,
        )

    with tab_opt:
        active_categories = st.session_state.platform_categories.get(
            active_platform.id, active_platform.default_categories
        )

        col1, col2 = st.columns([MAIN_COL_INPUT, MAIN_COL_STATS])

        with col1:
            st.subheader(f"Concept / Draft Input — {active_platform.name}")

            # Apply pending input transfer (e.g. from Cascade 'Deep Optimize') BEFORE text_area renders
            if st.session_state.get("_pending_input") is not None:
                st.session_state.main_text_input = st.session_state._pending_input
                st.session_state._pending_input = None

            if (
                st.session_state.get("last_error")
                and not st.session_state.optimization_running
            ):
                st.error(st.session_state.last_error)

            def on_history_select() -> None:
                if st.session_state.history_selector:
                    st.session_state.main_text_input = st.session_state.history_selector
                    st.session_state.history_selector = ""

            if st.session_state.input_history:

                def format_history_option(x: str) -> str:
                    if x == "":
                        return "Select from previous inputs..."
                    idx = (
                        st.session_state.input_history.index(x)
                        if x in st.session_state.input_history
                        else -1
                    )
                    prefix = (
                        HISTORY_RECENT_INDICATOR
                        if 0 <= idx < HISTORY_RECENT_COUNT
                        else ""
                    )
                    truncated = (
                        x[:HISTORY_TRUNCATE_LENGTH] + "..."
                        if len(x) > HISTORY_TRUNCATE_LENGTH
                        else x
                    )
                    return f"{prefix}{truncated}"

                st.selectbox(
                    "Load from history:",
                    options=[""] + st.session_state.input_history,
                    format_func=format_history_option,
                    key="history_selector",
                    on_change=on_history_select,
                )

            input_text = st.text_area(
                "Enter your idea, rough notes, offer, or draft (English or Arabic):",
                placeholder="Paste raw notes, a technical insight, a product offer, or a draft post...",
                height=INPUT_HEIGHT,
                key="main_text_input",
            )

            with st.expander(
                "🎙️ Your Voice / Style Examples (Optional)", expanded=False
            ):
                st.text_area(
                    "Paste 2–3 of your best past posts (separated by a line with ---):",
                    placeholder="Example post 1...\n\n---\n\nExample post 2...",
                    height=110,
                    key="style_examples_text",
                )

            btn_col1, btn_col2, btn_col3 = st.columns([2, 1.5, 1.5])
            can_start = (
                bool(input_text.strip())
                and len(active_categories) > 0
                and not st.session_state.optimization_running
            )

            with btn_col1:
                start_clicked = st.button(
                    f"▶ Optimize {active_platform.short_label}",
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
                    help="Suggests the best Anchor platform & Cascade targets for this idea in 1 fast call.",
                )
            with btn_col3:
                rerun_clicked = st.button(
                    "🔄 Fresh Seed", width="stretch", disabled=not can_start
                )

            # Handle Smart Route click
            if route_clicked and input_text.strip():
                with st.spinner("🧭 Analyzing idea & recommending best platforms..."):
                    try:
                        import dspy

                        router_lm = get_evaluator_lm(
                            eval_model, use_cache=st.session_state.use_cache
                        )
                        adapter = get_dspy_adapter(adapter_key)
                        router = ContentRouterModule()
                        with dspy.context(
                            lm=router_lm, adapter=adapter, track_usage=True
                        ):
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
                save_settings(
                    build_settings_dict(
                        selected_model=gen_model,
                        evaluator_model=eval_model,
                        iterations=iterations,
                        patience=patience,
                        use_cache=bool(st.session_state.use_cache),
                        adapter=adapter_key,
                        use_parallel_angles=use_parallel,
                        enable_streaming=enable_streaming,
                        use_compiled_voice=bool(st.session_state.use_compiled_voice),
                        platform_id=switched_anchor,
                        active_platforms=active_platforms,
                        persona_id=active_persona.id,
                        language=output_language,
                        free_models_only=bool(st.session_state.free_models_only),
                    )
                )
                SessionStateManager.reset_optimization_state()
                st.rerun()

            if (
                st.session_state.completion_message
                and not st.session_state.optimization_running
            ):
                st.success(st.session_state.completion_message)

            progress_placeholder = st.empty()
            status_placeholder = st.empty()
            live_preview_placeholder = st.empty()

            if not st.session_state.optimization_running:
                render_best_output_display(
                    best_content=st.session_state.best_content,
                    platform=active_platform,
                    original_text=st.session_state.optimizing_text,
                    add_numbering=st.session_state.add_numbering,
                    target_tweet_index=st.session_state.target_tweet_index,
                )
                render_parallel_angles_panel(st.session_state.parallel_candidates)
                render_rejected_candidate(
                    best_content=st.session_state.best_content,
                    candidate_content=st.session_state.candidate_content,
                    platform=active_platform,
                    target_tweet_index=st.session_state.target_tweet_index,
                )

                # Any-to-Any Parallel Cascade section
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
                        f"⚡ Generating parallel drafts for {len(target_ids)} platform(s)..."
                    ):
                        try:
                            import dspy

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
                                    style_examples=style_examples,
                                    target_parts=st.session_state.thread_length,
                                )
                            usage = collect_lm_history_usage(
                                snap, gen_lm, fallback_usage=repurposer.last_usage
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
                    save_settings(
                        build_settings_dict(
                            selected_model=gen_model,
                            evaluator_model=eval_model,
                            iterations=iterations,
                            patience=patience,
                            use_cache=bool(st.session_state.use_cache),
                            adapter=adapter_key,
                            use_parallel_angles=use_parallel,
                            enable_streaming=enable_streaming,
                            use_compiled_voice=bool(
                                st.session_state.use_compiled_voice
                            ),
                            platform_id=target_pid,
                            active_platforms=active_platforms,
                            persona_id=active_persona.id,
                            language=output_language,
                            free_models_only=bool(st.session_state.free_models_only),
                        )
                    )
                    SessionStateManager.reset_optimization_state()
                    SessionStateManager.update(
                        optimizing_text=seed_text.strip(),
                        optimization_running=True,
                    )
                    st.rerun()

            render_inspector_panels(
                st.session_state.generator_inputs, st.session_state.evaluator_inputs
            )

        with col2:
            st.session_state.stats_placeholders = render_optimization_stats(
                iteration_count=st.session_state.iteration_count,
                best_score=st.session_state.best_score,
                no_improvement_count=st.session_state.no_improvement_count,
                patience=patience,
                last_temp=st.session_state.last_temperature,
                token_usage=st.session_state.run_token_usage,
            )

            if st.session_state.scores_history:
                render_latest_evaluation(
                    st.session_state.scores_history[-1],
                    item_label=active_platform.item_label,
                )
                st.subheader("Weighted Score Trend")
                scores = [ev.weighted_score() for ev in st.session_state.scores_history]
                st.line_chart(scores)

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
                active_platform, active_persona, language=output_language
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

        if st.session_state.scores_history:
            render_score_history(st.session_state.scores_history)

        render_saved_results_history(st.session_state.optimization_history)


if __name__ == "__main__":
    main()
