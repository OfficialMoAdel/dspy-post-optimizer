"""
Modular Streamlit UI components for DSPy Tweet & Thread Optimizer v7.
Includes GEPA Voice Trainer panel, live token usage display, and parallel angle cards.
"""

from typing import Any, Dict, List, Optional, Union
import pandas as pd
import streamlit as st
from constants import (
    CATEGORY_DISPLAY_MAX_LENGTH,
    CATEGORY_IMPROVEMENT_MAX_LENGTH,
    CHART_HEIGHT,
    COLOR_BACKGROUND_DARK,
    COLOR_FAILURE,
    COLOR_NEUTRAL,
    COLOR_PRIMARY,
    COLOR_SUCCESS,
    GEPA_DEFAULT_BUDGET,
    GEPA_MAX_BUDGET,
    GEPA_MIN_BUDGET,
    GEPA_MIN_EXAMPLES,
    MAX_SCORE,
    TWEET_MAX_LENGTH,
)
from gepa_trainer import (
    build_gepa_dataset,
    compile_voice_with_gepa,
    delete_compiled_profile,
    get_profile_info,
    is_gepa_available,
)
from helpers import (
    format_thread_for_export,
    parse_style_examples_text,
    render_word_diff_html,
    thread_tweet_max_length,
    truncate_category_display,
    tweet_effective_length,
)
from models import CategoryConfig, EvaluationResult, OptimizationRecord, TokenUsage


def render_custom_css() -> None:
    st.markdown(
        f"""
        <style>
            .main-header {{
                color: {COLOR_PRIMARY};
                text-align: center;
                font-size: 2.3rem;
                font-weight: bold;
                margin-bottom: 1.2rem;
            }}
            .category-item {{
                background-color: {COLOR_BACKGROUND_DARK};
                padding: 0.75rem 1rem;
                margin: 0.4rem 0;
                border-left: 3px solid {COLOR_PRIMARY};
                border-radius: 5px;
            }}
            .iteration-info {{
                background-color: {COLOR_BACKGROUND_DARK};
                padding: 1rem;
                border-radius: 5px;
                margin: 0.75rem 0;
            }}
            .best-tweet-container {{
                background-color: {COLOR_BACKGROUND_DARK};
                padding: 1.25rem;
                border-left: 4px solid {COLOR_PRIMARY};
                border-radius: 6px;
                margin: 0.5rem 0;
            }}
            .thread-card {{
                background-color: {COLOR_BACKGROUND_DARK};
                padding: 1rem 1.2rem;
                border-left: 4px solid {COLOR_PRIMARY};
                border-radius: 6px;
                margin: 0.6rem 0;
            }}
            .thread-card-target {{
                border-left: 4px solid #ffaa00 !important;
            }}
            .char-ok {{ color: #4caf50; font-weight: 600; font-size: 0.85rem; }}
            .char-warn {{ color: #ff9800; font-weight: 600; font-size: 0.85rem; }}
            .char-over {{ color: #f44336; font-weight: 700; font-size: 0.85rem; }}
            .diff-box {{
                background-color: #141414;
                padding: 1rem;
                border-radius: 6px;
                line-height: 1.7;
            }}
            .diff-del {{
                background-color: rgba(255, 60, 60, 0.25);
                text-decoration: line-through;
                padding: 0 3px;
                border-radius: 3px;
            }}
            .diff-add {{
                background-color: rgba(0, 220, 100, 0.25);
                padding: 0 3px;
                border-radius: 3px;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_main_header() -> None:
    st.markdown('<h1 class="main-header">DSPy Tweet & Thread Optimizer v7</h1>', unsafe_allow_html=True)


def _char_badge(text: str, budget: int = TWEET_MAX_LENGTH) -> str:
    eff = tweet_effective_length(text)
    if eff > budget:
        css = "char-over"
    elif eff >= int(budget * 0.9):
        css = "char-warn"
    else:
        css = "char-ok"
    return f'<span class="{css}">{eff}/{budget} chars</span>'


def render_category_management(mode: str) -> None:
    from utils import save_categories, save_thread_categories

    is_thread = mode == "thread"
    state_key = "thread_categories" if is_thread else "categories"
    saver = save_thread_categories if is_thread else save_categories
    categories: List[CategoryConfig] = st.session_state[state_key]

    st.subheader("Thread Categories" if is_thread else "Tweet Categories")

    with st.expander("➕ Add Weighted Category"):
        cat_name = st.text_input("Name", placeholder="e.g., Hook Strength", key=f"new_cat_name_{mode}")
        cat_desc = st.text_area(
            "Description",
            placeholder="What should the evaluator reward or penalize?",
            key=f"new_cat_desc_{mode}",
        )
        cat_weight = st.slider(
            "Weight",
            min_value=0.5,
            max_value=3.0,
            value=1.0,
            step=0.1,
            key=f"new_cat_weight_{mode}",
        )
        if st.button("Add Category", key=f"add_cat_btn_{mode}"):
            if cat_name.strip():
                categories.append(
                    CategoryConfig(
                        name=cat_name.strip(),
                        description=cat_desc.strip(),
                        weight=cat_weight,
                    )
                )
                saver(categories)
                st.rerun()

    if categories:
        for i, cat in enumerate(categories):
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(
                    f'<div class="category-item"><strong>{cat.name}</strong> '
                    f'(w={cat.weight:.1f})<br><small>{cat.description}</small></div>',
                    unsafe_allow_html=True,
                )
            with col2:
                if st.button("✕", key=f"del_{mode}_{i}", help="Delete category"):
                    categories.pop(i)
                    saver(categories)
                    st.rerun()
    else:
        st.warning("Add at least one category to enable optimization.")


def render_best_output_display(
    best_content: Union[str, List[str]],
    mode: str,
    original_text: str = "",
    add_numbering: bool = True,
    target_tweet_index: Optional[int] = None,
) -> None:
    if mode == "thread":
        st.subheader("Current Best Thread")
        if isinstance(best_content, list) and best_content:
            budget = thread_tweet_max_length(add_numbering)
            total = len(best_content)
            for idx, tweet in enumerate(best_content):
                is_target = target_tweet_index == idx
                card_cls = "thread-card thread-card-target" if is_target else "thread-card"
                label = f"Tweet {idx + 1}/{total}" + (" — 🎯 Last Refined" if is_target else "")
                st.markdown(
                    f'<div class="{card_cls}">'
                    f'<div style="display:flex;justify-content:space-between;margin-bottom:0.4rem;">'
                    f'<strong>{label}</strong>{_char_badge(tweet, budget)}</div>'
                    f'<div>{tweet}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            with st.expander("📋 Copy Full Thread (Ready for X)", expanded=False):
                st.code(format_thread_for_export(best_content, add_numbering=add_numbering), language=None)
        else:
            st.info("No optimized thread yet. Enter your concept above and click **Optimize**.")
    else:
        st.subheader("Current Best Tweet")
        if isinstance(best_content, str) and best_content.strip():
            st.markdown(
                f'<div class="best-tweet-container">'
                f'<div style="text-align:right;margin-bottom:0.4rem;">{_char_badge(best_content, TWEET_MAX_LENGTH)}</div>'
                f'<div>{best_content}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            with st.expander("📋 Copy Tweet", expanded=False):
                st.code(best_content, language=None)

            if original_text.strip() and original_text.strip() != best_content.strip():
                with st.expander("🔍 Diff vs Original Draft", expanded=False):
                    diff_html = render_word_diff_html(original_text.strip(), best_content.strip())
                    st.markdown(f'<div class="diff-box">{diff_html}</div>', unsafe_allow_html=True)
        else:
            st.info("No optimized tweet yet. Enter text above and click **Optimize**.")


def render_parallel_angles_panel(parallel_candidates: List[Dict[str, str]]) -> None:
    if not parallel_candidates:
        return
    with st.expander(f"⚡ Parallel Multi-Angle Drafts ({len(parallel_candidates)} Angles → MultiChainComparison)", expanded=False):
        for item in parallel_candidates:
            st.markdown(f"**{item.get('angle', 'Angle')}** (`{item.get('chars', '')}`)")
            st.write(item.get("draft", ""))
            st.divider()


def render_rejected_candidate(
    best_content: Union[str, List[str]],
    candidate_content: Union[str, List[str]],
    mode: str,
    target_tweet_index: Optional[int] = None,
) -> None:
    if not candidate_content or candidate_content == best_content:
        return
    with st.expander("🔄 Latest Rejected Attempt (Didn't Beat Best Score)", expanded=False):
        if mode == "thread" and isinstance(candidate_content, list):
            if target_tweet_index is not None and 0 <= target_tweet_index < len(candidate_content):
                st.write(f"**Rejected rewrite for Tweet #{target_tweet_index + 1}:**")
                st.write(candidate_content[target_tweet_index])
            else:
                st.write(format_thread_for_export(candidate_content, add_numbering=True))
        elif isinstance(candidate_content, str):
            st.write(candidate_content)
            st.markdown(_char_badge(candidate_content, TWEET_MAX_LENGTH), unsafe_allow_html=True)


def render_optimization_stats(
    iteration_count: int,
    best_score: float,
    no_improvement_count: int,
    patience: int,
    last_temp: float,
    token_usage: TokenUsage,
) -> Dict[str, Any]:
    st.subheader("Optimization Stats")
    st.markdown('<div class="iteration-info">', unsafe_allow_html=True)
    iteration_placeholder = st.empty()
    score_placeholder = st.empty()
    no_improvement_placeholder = st.empty()
    temp_placeholder = st.empty()
    tokens_placeholder = st.empty()

    iteration_placeholder.write(f"**Iteration:** {iteration_count}")
    score_placeholder.write(f"**Best Weighted Score:** {best_score:.2f}")
    no_improvement_placeholder.write(f"**No Improvement:** {no_improvement_count}/{patience}")
    temp_placeholder.write(f"**Generator Temp:** {last_temp:.1f}")
    tokens_placeholder.write(f"**Tokens Used:** {token_usage.formatted_summary()}")
    st.markdown("</div>", unsafe_allow_html=True)

    return {
        "iteration": iteration_placeholder,
        "score": score_placeholder,
        "no_improvement": no_improvement_placeholder,
        "temp": temp_placeholder,
        "tokens": tokens_placeholder,
    }


def render_latest_evaluation(latest_evaluation: EvaluationResult) -> None:
    st.subheader("Latest Evaluation")
    st.caption(f"Weighted Score: **{latest_evaluation.weighted_score():.2f}/{MAX_SCORE}**")
    if latest_evaluation.weakest_tweet_index is not None:
        st.info(
            f"🎯 **Weakest Tweet:** #{latest_evaluation.weakest_tweet_index + 1} — "
            f"{latest_evaluation.weakest_tweet_critique}"
        )
    for ev in latest_evaluation.evaluations:
        with st.expander(f"**{ev.category}: {ev.score}/{MAX_SCORE}**", expanded=False):
            st.write(ev.reasoning)


def render_inspector_panels(generator_inputs: Dict[str, Any], evaluator_inputs: Dict[str, Any]) -> None:
    if generator_inputs:
        with st.expander("🛠️ Generator Inputs (Last Step)", expanded=False):
            st.json(generator_inputs)
    if evaluator_inputs:
        with st.expander("🧪 Evaluator Inputs (Last Step)", expanded=False):
            st.json(evaluator_inputs)


def render_score_history(scores_history: List[EvaluationResult]) -> None:
    st.divider()
    st.subheader("Detailed Score History")

    tab1, tab2 = st.tabs(["Weighted Score", "Category Breakdown"])

    with tab1:
        weighted_scores = [ev.weighted_score() for ev in scores_history]
        df_avg = pd.DataFrame(
            {
                "Step": list(range(len(weighted_scores))),
                "Weighted Score": weighted_scores,
            }
        )
        st.line_chart(df_avg.set_index("Step"), width="stretch", height=CHART_HEIGHT)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Starting Score", f"{weighted_scores[0]:.2f}")
        with col2:
            st.metric("Best Score", f"{max(weighted_scores):.2f}")
        with col3:
            improvement = max(weighted_scores) - weighted_scores[0]
            st.metric("Net Gain", f"{improvement:+.2f}", delta=f"{improvement:+.2f}")

    with tab2:
        recorded_cats = [ev.category for ev in scores_history[0].evaluations]
        data: Dict[str, List[Any]] = {"Step": list(range(len(scores_history)))}

        for i, cat_name in enumerate(recorded_cats):
            short_name = truncate_category_display(cat_name, CATEGORY_DISPLAY_MAX_LENGTH)
            data[short_name] = [
                res.evaluations[i].score if i < len(res.evaluations) else None
                for res in scores_history
            ]

        df_categories = pd.DataFrame(data)
        st.line_chart(df_categories.set_index("Step"), width="stretch", height=CHART_HEIGHT)

        st.subheader("Category Improvements (Start → Best Step)")
        best_step = max(scores_history, key=lambda r: r.weighted_score())
        for i, cat_name in enumerate(recorded_cats):
            if i >= len(best_step.evaluations):
                continue
            initial_score = scores_history[0].evaluations[i].score
            best_cat_score = best_step.evaluations[i].score
            diff = best_cat_score - initial_score
            color = COLOR_SUCCESS if diff > 0 else COLOR_FAILURE if diff < 0 else COLOR_NEUTRAL
            short_cat = truncate_category_display(cat_name, CATEGORY_IMPROVEMENT_MAX_LENGTH)
            st.markdown(
                f'<div class="category-item">'
                f'<strong>{short_cat}</strong><br>'
                f'Start: {initial_score}/{MAX_SCORE} → Best: {best_cat_score}/{MAX_SCORE} '
                f'<span style="color:{color}">({diff:+d})</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_saved_results_history(records: List[OptimizationRecord]) -> None:
    if not records:
        return
    st.divider()
    with st.expander(f"📚 Saved Winning Results ({len(records)})", expanded=False):
        for rec in records[:15]:
            badge = "🧵 Thread" if rec.mode == "thread" else "🐦 Single"
            preview = rec.input_text[:60] + ("..." if len(rec.input_text) > 60 else "")
            tok_str = f" | {rec.total_tokens:,} tok" if rec.total_tokens else ""
            gepa_str = " | 🧠 GEPA" if rec.used_compiled_voice else ""
            with st.expander(f"{badge} | Score {rec.best_score:.2f}{tok_str}{gepa_str} | {rec.timestamp} — {preview}"):
                st.caption(
                    f"Generator: `{rec.generator_model}` | Evaluator: `{rec.evaluator_model}` | Adapter: `{rec.adapter_used}`"
                )
                if isinstance(rec.best_output, list):
                    st.code(format_thread_for_export(rec.best_output, add_numbering=True), language=None)
                else:
                    st.code(rec.best_output, language=None)


def render_gepa_trainer_tab(
    available_models: Dict[str, str],
    gen_model: str,
    eval_model: str,
    adapter_key: str,
) -> None:
    """Render the dedicated `🧠 Train My Voice (GEPA)` tab."""
    from utils import get_dspy_adapter, get_dspy_lm, get_evaluator_lm

    st.subheader("🧠 Compile & Save Your Voice Profile with dspy.GEPA")
    st.markdown(
        "Instead of only optimizing one tweet at a time, **dspy.GEPA** reads your Judge's textual critiques "
        "across multiple examples, reflects on recurring weaknesses, and compiles stronger prompt instructions "
        "saved in `compiled_profiles/` so even free models write closer to your voice on Iteration 1."
    )

    gepa_ok, gepa_msg = is_gepa_available()
    if not gepa_ok:
        st.warning(f"⚠️ {gepa_msg}")

    if st.session_state.get("gepa_last_message"):
        st.success(st.session_state.gepa_last_message)

    col_left, col_right = st.columns([2, 1])

    with col_left:
        target_label = st.radio(
            "Target Voice Profile to Compile",
            options=["🐦 Single Tweet (x_single_voice.json)", "🧵 Surgical Thread Refiner (x_thread_voice.json)"],
            horizontal=True,
            key="gepa_target_mode_radio",
        )
        target_mode = "thread" if "Thread" in target_label else "single"
        active_cats = (
            st.session_state.thread_categories if target_mode == "thread" else st.session_state.categories
        )

        matching_history = [
            rec for rec in st.session_state.optimization_history if rec.mode == target_mode
        ]
        use_history = st.checkbox(
            f"Include {len(matching_history)} saved runs from optimization_history.json",
            value=len(matching_history) > 0,
            key="gepa_use_history",
        )

        custom_text = st.text_area(
            "Add extra concepts or your best past tweets (separated by blank lines or ---):",
            placeholder="Concept or winning tweet #1...\n\n---\n\nConcept or winning tweet #2...",
            height=150,
            key="gepa_custom_examples",
        )

        history_subset = matching_history if use_history else []
        style_examples = parse_style_examples_text(st.session_state.style_examples_text)
        dataset = build_gepa_dataset(
            mode=target_mode,
            history_records=history_subset,
            custom_examples_text=custom_text,
            categories=active_cats,
            style_examples=style_examples,
        )
        st.caption(f"Prepared **{len(dataset)}** training examples (minimum required: {GEPA_MIN_EXAMPLES}).")

        model_names = list(available_models.keys())
        model_values = list(available_models.values())
        default_refl_idx = model_values.index(gen_model) if gen_model in model_values else 0

        refl_name = st.selectbox(
            "Reflection LM (analyzes critiques & rewrites instructions)",
            options=model_names,
            index=default_refl_idx,
            key="gepa_reflection_model",
            help="Tip: A strong model used once during compilation produces instructions you can reuse for free later.",
        )
        reflection_model_id = available_models[refl_name]

        budget = st.slider(
            "GEPA Budget (max_metric_calls)",
            min_value=GEPA_MIN_BUDGET,
            max_value=GEPA_MAX_BUDGET,
            value=GEPA_DEFAULT_BUDGET,
            step=2,
            help="Controls total evaluator rollouts. Keep at 8–14 on free OpenRouter accounts to respect daily rate limits.",
        )

        can_compile = gepa_ok and len(dataset) >= GEPA_MIN_EXAMPLES and len(active_cats) > 0
        if st.button("🧠 Compile & Save Voice Profile", type="primary", width="stretch", disabled=not can_compile):
            with st.spinner(f"Running dspy.GEPA ({budget} metric calls) — this may take 1–3 minutes..."):
                try:
                    gen_lm = get_dspy_lm(gen_model, use_cache=st.session_state.use_cache)
                    eval_lm = get_evaluator_lm(eval_model, use_cache=st.session_state.use_cache)
                    refl_lm = get_dspy_lm(reflection_model_id, temperature=0.8, use_cache=False)
                    adapter = get_dspy_adapter(adapter_key)

                    profile_info, usage = compile_voice_with_gepa(
                        mode=target_mode,
                        trainset=dataset,
                        categories=active_cats,
                        generator_lm=gen_lm,
                        evaluator_lm=eval_lm,
                        reflection_lm=refl_lm,
                        adapter=adapter,
                        max_metric_calls=budget,
                    )
                    st.session_state.gepa_last_message = (
                        f"✓ Compiled & saved `{profile_info.path}` from {profile_info.num_examples} examples | "
                        f"Tokens: **{usage.formatted_summary()}**"
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"GEPA compilation failed: {str(e)}")

    with col_right:
        st.subheader("Saved Profile Status")
        info = get_profile_info(target_mode)
        if info.exists:
            st.success(f"Active profile found: `{info.path}`")
            st.write(f"**Saved:** {info.saved_at or 'Unknown'}")
            st.write(f"**Examples:** {info.num_examples}")
            st.write(f"**Budget:** {info.budget_calls} calls")
            st.write(f"**Reflection LM:** `{info.reflection_model}`")
            if info.learned_instructions:
                with st.expander("📜 Learned Instructions", expanded=True):
                    st.code(info.learned_instructions, language=None)
            if st.button("🗑️ Delete Compiled Profile", width="stretch"):
                delete_compiled_profile(target_mode)
                st.session_state.gepa_last_message = f"Deleted `{info.path}`."
                st.rerun()
        else:
            st.info(
                f"No compiled profile yet at `{info.path}`.\n\n"
                "Run a few optimizations (or paste 2+ tweets on the left) and click **Compile & Save**."
            )
