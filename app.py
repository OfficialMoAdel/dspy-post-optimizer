"""
Main Streamlit entry point for DSPy Tweet & Thread Optimizer v7 (DSPy 3.5).
Features:
- Live OpenRouter model catalog + Free models filter
- Selectable DSPy 3.5 Adapter (XMLAdapter / BAMLAdapter / JSONAdapter / ChatAdapter)
- Parallel Multi-Angle Opening (dspy.Parallel + dspy.MultiChainComparison)
- Live Streaming (dspy.streamify) & stage status updates
- Accurate LM history delta token counter (including cache hits)
- Dedicated `🧠 Train My Voice (GEPA)` tab with `compiled_profiles/` persistence
"""

from dotenv import load_dotenv
import streamlit as st

load_dotenv()

from constants import (
    AVAILABLE_ADAPTERS,
    HISTORY_RECENT_COUNT,
    HISTORY_RECENT_INDICATOR,
    HISTORY_TRUNCATE_LENGTH,
    INPUT_HEIGHT,
    MAIN_COL_INPUT,
    MAIN_COL_STATS,
    MAX_THREAD_LENGTH,
    MIN_THREAD_LENGTH,
    PAGE_LAYOUT,
    PAGE_TITLE,
)
from dspy_modules import (
    ParallelAngleExplorerModule,
    SurgicalTweetRefinerModule,
    ThreadDrafterModule,
    ThreadEvaluatorModule,
    ThreadOutlineModule,
    TweetEvaluatorModule,
    TweetGeneratorModule,
)
from gepa_trainer import apply_compiled_profile_to_module, get_profile_info
from helpers import build_settings_dict, parse_style_examples_text
from hill_climbing import HillClimbingOptimizer, SurgicalThreadOptimizer
from optimization_manager import OptimizationManager
from session_state_manager import SessionStateManager
from ui_components import (
    render_best_output_display,
    render_category_management,
    render_custom_css,
    render_gepa_trainer_tab,
    render_inspector_panels,
    render_latest_evaluation,
    render_main_header,
    render_optimization_stats,
    render_parallel_angles_panel,
    render_rejected_candidate,
    render_saved_results_history,
    render_score_history,
)
from utils import (
    add_to_input_history,
    fetch_openrouter_models,
    get_dspy_adapter,
    get_dspy_lm,
    get_evaluator_lm,
    initialize_dspy,
    load_categories,
    load_input_history,
    load_optimization_history,
    load_settings,
    load_thread_categories,
    save_input_history,
    save_settings,
)

st.set_page_config(page_title=PAGE_TITLE, layout=PAGE_LAYOUT)
render_custom_css()


def initialize_session_state() -> None:
    settings = load_settings()
    categories = load_categories()
    thread_categories = load_thread_categories()
    input_history = load_input_history()
    opt_history = load_optimization_history()
    SessionStateManager.initialize(
        categories=categories,
        thread_categories=thread_categories,
        input_history=input_history,
        optimization_history=opt_history,
        settings=settings,
    )


def _safe_index(value: str, mapping: dict) -> int:
    values = list(mapping.values())
    return values.index(value) if value in values else 0


def render_sidebar_configuration() -> tuple:
    with st.sidebar:
        st.header("Configuration")

        mode_label = st.radio(
            "Optimization Mode",
            options=["🐦 Single Tweet", "🧵 Surgical Thread"],
            index=0 if st.session_state.mode == "single" else 1,
            horizontal=True,
        )
        new_mode = "thread" if "Thread" in mode_label else "single"
        if new_mode != st.session_state.mode:
            st.session_state.mode = new_mode
            SessionStateManager.reset_optimization_state()
            st.rerun()

        if st.session_state.mode == "thread":
            st.session_state.thread_length = st.slider(
                "Target Thread Length (tweets)",
                min_value=MIN_THREAD_LENGTH,
                max_value=MAX_THREAD_LENGTH,
                value=st.session_state.thread_length,
            )
            st.session_state.add_numbering = st.checkbox(
                "Reserve space & add numbering (1/N)",
                value=st.session_state.add_numbering,
            )

        st.divider()
        st.subheader("Model & DSPy 3.5 Settings")

        filter_col, refresh_col = st.columns([3, 1])
        with filter_col:
            free_only = st.checkbox(
                "🆓 Free models only",
                value=st.session_state.get("free_models_only", True),
                key="free_models_only",
                help="Filter OpenRouter catalog to zero-cost (:free) models only.",
            )
        with refresh_col:
            if st.button("🔄", help="Refresh OpenRouter models list"):
                fetch_openrouter_models.clear()
                st.rerun()

        available_models = fetch_openrouter_models(free_only=free_only)
        st.caption(f"Loaded **{len(available_models)}** OpenRouter models (type to search).")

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

        adapter_names = list(AVAILABLE_ADAPTERS.keys())
        adapter_label = st.selectbox(
            "DSPy Adapter",
            options=adapter_names,
            index=_safe_index(st.session_state.adapter, AVAILABLE_ADAPTERS),
            help="XMLAdapter is DSPy 3.5's default and handles reasoning/free models reliably.",
        )
        new_adapter = AVAILABLE_ADAPTERS[adapter_label]

        use_parallel = st.checkbox(
            "⚡ Parallel 3-Angle Opening (MultiChainComparison)",
            value=bool(st.session_state.use_parallel_angles),
            help="Generates 3 distinct angles in parallel and synthesizes the strongest opening/hook.",
        )

        enable_streaming = st.checkbox(
            "📡 Live Streaming (dspy.streamify)",
            value=bool(st.session_state.enable_streaming),
            help="Streams tweet text token-by-token with live stage updates instead of waiting silently.",
        )

        profile_info = get_profile_info(st.session_state.mode)
        use_compiled_voice = st.checkbox(
            "🧠 Use Compiled Voice Profile (GEPA)",
            value=bool(st.session_state.use_compiled_voice),
            disabled=not profile_info.exists,
            help=(
                f"Active profile: {profile_info.path}"
                if profile_info.exists
                else "Train a profile in the '🧠 Train My Voice (GEPA)' tab first."
            ),
        )
        if profile_info.exists and use_compiled_voice:
            st.caption(f"✅ Using GEPA voice (`{profile_info.path}`)")

        use_cache = st.checkbox(
            "Enable DSPy Cache",
            value=st.session_state.use_cache,
            help="Evaluator calls reuse cache safely; generator uses unique rollout_id per iteration.",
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
            or new_adapter != st.session_state.adapter
            or use_parallel != st.session_state.use_parallel_angles
            or enable_streaming != st.session_state.enable_streaming
            or use_compiled_voice != st.session_state.use_compiled_voice
            or use_cache != st.session_state.use_cache
            or iterations != st.session_state.iterations
            or patience != st.session_state.patience
        ):
            SessionStateManager.update(
                selected_model=new_gen_model,
                evaluator_model=new_eval_model,
                adapter=new_adapter,
                use_parallel_angles=use_parallel,
                enable_streaming=enable_streaming,
                use_compiled_voice=use_compiled_voice,
                use_cache=use_cache,
                iterations=int(iterations),
                patience=int(patience),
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
                )
            )

        st.divider()
        render_category_management(st.session_state.mode)

    return (
        available_models,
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

    tab_opt, tab_gepa = st.tabs(["🚀 Optimizer", "🧠 Train My Voice (GEPA)"])

    with tab_gepa:
        render_gepa_trainer_tab(
            available_models=available_models,
            gen_model=gen_model,
            eval_model=eval_model,
            adapter_key=adapter_key,
        )

    with tab_opt:
        mode = st.session_state.mode
        active_categories = (
            st.session_state.thread_categories if mode == "thread" else st.session_state.categories
        )

        col1, col2 = st.columns([MAIN_COL_INPUT, MAIN_COL_STATS])

        with col1:
            st.subheader("Concept / Draft Input")

            def on_history_select() -> None:
                if st.session_state.history_selector:
                    st.session_state.main_text_input = st.session_state.history_selector
                    st.session_state.history_selector = ""

            if st.session_state.input_history:
                def format_history_option(x: str) -> str:
                    if x == "":
                        return "Select from previous inputs..."
                    idx = st.session_state.input_history.index(x) if x in st.session_state.input_history else -1
                    prefix = HISTORY_RECENT_INDICATOR if 0 <= idx < HISTORY_RECENT_COUNT else ""
                    truncated = x[:HISTORY_TRUNCATE_LENGTH] + "..." if len(x) > HISTORY_TRUNCATE_LENGTH else x
                    return f"{prefix}{truncated}"

                st.selectbox(
                    "Load from history:",
                    options=[""] + st.session_state.input_history,
                    format_func=format_history_option,
                    key="history_selector",
                    on_change=on_history_select,
                )

            input_text = st.text_area(
                "Enter your tweet draft or thread concept:",
                placeholder="Paste rough notes, an idea, or a draft tweet...",
                height=INPUT_HEIGHT,
                key="main_text_input",
            )

            with st.expander("🎙️ Your Voice / Style Examples (Optional)", expanded=False):
                st.text_area(
                    "Paste 2–3 of your best past tweets (separated by blank lines or ---):",
                    placeholder="Example tweet 1...\n\n---\n\nExample tweet 2...",
                    height=110,
                    key="style_examples_text",
                )

            btn_col1, btn_col2, btn_col3 = st.columns([2, 2, 1])
            can_start = bool(input_text.strip()) and len(active_categories) > 0 and not st.session_state.optimization_running

            with btn_col1:
                start_clicked = st.button("▶ Optimize", type="primary", width="stretch", disabled=not can_start)
            with btn_col2:
                rerun_clicked = st.button("🔄 Rerun (Fresh Seed)", width="stretch", disabled=not can_start)
            with btn_col3:
                if st.button("⏹ Stop", width="stretch", disabled=not st.session_state.optimization_running):
                    st.session_state.stop_requested = True

            if st.session_state.completion_message and not st.session_state.optimization_running:
                st.success(st.session_state.completion_message)

            progress_placeholder = st.empty()
            status_placeholder = st.empty()
            live_preview_placeholder = st.empty()

            if not st.session_state.optimization_running:
                render_best_output_display(
                    best_content=st.session_state.best_content,
                    mode=mode,
                    original_text=st.session_state.optimizing_text,
                    add_numbering=st.session_state.add_numbering,
                    target_tweet_index=st.session_state.target_tweet_index,
                )
                render_parallel_angles_panel(st.session_state.parallel_candidates)
                render_rejected_candidate(
                    best_content=st.session_state.best_content,
                    candidate_content=st.session_state.candidate_content,
                    mode=mode,
                    target_tweet_index=st.session_state.target_tweet_index,
                )

            render_inspector_panels(st.session_state.generator_inputs, st.session_state.evaluator_inputs)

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
                render_latest_evaluation(st.session_state.scores_history[-1])
                st.subheader("Weighted Score Trend")
                scores = [ev.weighted_score() for ev in st.session_state.scores_history]
                st.line_chart(scores)

        if start_clicked or rerun_clicked:
            if rerun_clicked:
                st.session_state.run_seed += 1

            st.session_state.input_history = add_to_input_history(st.session_state.input_history, input_text)
            save_input_history(st.session_state.input_history)

            SessionStateManager.reset_optimization_state()
            SessionStateManager.update(
                optimizing_text=input_text.strip(),
                optimization_running=True,
            )
            st.rerun()

        if st.session_state.optimization_running and st.session_state.optimizing_text:
            generator_lm = get_dspy_lm(gen_model, use_cache=st.session_state.use_cache)
            evaluator_lm = get_evaluator_lm(eval_model, use_cache=st.session_state.use_cache)
            adapter = get_dspy_adapter(adapter_key)
            angle_explorer = ParallelAngleExplorerModule() if use_parallel else None
            style_examples = parse_style_examples_text(st.session_state.style_examples_text)
            compiled_loaded = False

            if mode == "thread":
                refiner_mod = SurgicalTweetRefinerModule()
                if active_compiled_voice:
                    compiled_loaded = apply_compiled_profile_to_module(refiner_mod, "thread")
                optimizer = SurgicalThreadOptimizer(
                    outliner=ThreadOutlineModule(),
                    drafter=ThreadDrafterModule(),
                    refiner=refiner_mod,
                    evaluator=ThreadEvaluatorModule(),
                    categories=active_categories,
                    generator_lm=generator_lm,
                    evaluator_lm=evaluator_lm,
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
                gen_mod = TweetGeneratorModule()
                if active_compiled_voice:
                    compiled_loaded = apply_compiled_profile_to_module(gen_mod, "single")
                optimizer = HillClimbingOptimizer(
                    generator=gen_mod,
                    evaluator=TweetEvaluatorModule(),
                    categories=active_categories,
                    generator_lm=generator_lm,
                    evaluator_lm=evaluator_lm,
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
                    mode=mode,
                    iterations=iterations,
                    patience=patience,
                    progress_placeholder=progress_placeholder,
                    status_placeholder=status_placeholder,
                    live_preview_placeholder=live_preview_placeholder,
                    used_compiled_voice=compiled_loaded,
                )
            except Exception as e:
                st.session_state.completion_message = ""
                st.error(f"Optimization failed: {str(e)}")
            finally:
                st.session_state.optimization_running = False
                st.session_state.stop_requested = False
                st.rerun()

        if st.session_state.scores_history:
            render_score_history(st.session_state.scores_history)

        render_saved_results_history(st.session_state.optimization_history)


if __name__ == "__main__":
    main()
