"""
Modular Streamlit UI components for DSPy Social Content Optimizer v8.
Includes:
- RTL/Arabic auto-direction for output cards
- Smart Content Router recommendation banner
- Any-to-Any Parallel Cascade repurposing bar with per-platform "🔥 Deep Optimize"
- Multi-platform GEPA Voice Trainer tab with validation stats
"""

import html
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import streamlit as st

from post_optimizer.constants import (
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
    LANGUAGE_OPTIONS,
    MAX_SCORE,
)
from post_optimizer.core.gepa_trainer import (
    build_gepa_dataset,
    compile_voice_with_gepa,
    delete_compiled_profile,
    get_profile_info,
    is_gepa_available,
)
from post_optimizer.helpers import (
    format_thread_for_export,
    is_rtl_text,
    parse_style_examples_text,
    platform_effective_length,
    render_word_diff_html,
    thread_tweet_max_length,
    truncate_category_display,
)
from post_optimizer.models import (
    CascadeDraft,
    CategoryConfig,
    EvaluationResult,
    OptimizationRecord,
    PersonaPreset,
    PlatformProfile,
    RouteRecommendation,
    TokenUsage,
)
from post_optimizer.platforms import get_platform_profile


def render_custom_css() -> None:
    st.markdown(
        f"""
        <style>
            .main-header {{
                color: {COLOR_PRIMARY};
                text-align: center;
                font-size: 2.2rem;
                font-weight: bold;
                margin-bottom: 1rem;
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
                white-space: pre-wrap;
                line-height: 1.6;
            }}
            .thread-card {{
                background-color: {COLOR_BACKGROUND_DARK};
                padding: 1rem 1.2rem;
                border-left: 4px solid {COLOR_PRIMARY};
                border-radius: 6px;
                margin: 0.6rem 0;
                white-space: pre-wrap;
                line-height: 1.55;
            }}
            .thread-card-target {{
                border-left: 4px solid #ffaa00 !important;
            }}
            .cascade-card {{
                background-color: #161616;
                padding: 1rem 1.2rem;
                border-left: 4px solid #2196f3;
                border-radius: 6px;
                margin: 0.5rem 0;
                white-space: pre-wrap;
                line-height: 1.55;
            }}
            .rtl-box {{
                direction: rtl;
                text-align: right;
            }}
            .char-ok {{ color: #4caf50; font-weight: 600; font-size: 0.85rem; }}
            .char-warn {{ color: #ff9800; font-weight: 600; font-size: 0.85rem; }}
            .char-over {{ color: #f44336; font-weight: 700; font-size: 0.85rem; }}
            .diff-box {{
                background-color: #141414;
                padding: 1rem;
                border-radius: 6px;
                line-height: 1.7;
                white-space: pre-wrap;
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
    st.markdown(
        '<h1 class="main-header">DSPy Social Content Optimizer v8</h1>',
        unsafe_allow_html=True,
    )


def _char_badge(
    text: str, platform: PlatformProfile, custom_budget: Optional[int] = None
) -> str:
    budget = custom_budget if custom_budget is not None else platform.max_chars
    eff = platform_effective_length(text, platform)
    if eff > budget:
        css = "char-over"
    elif eff >= int(budget * 0.9):
        css = "char-warn"
    else:
        css = "char-ok"
    fold_note = ""
    if platform.hook_fold_chars and platform.kind == "single":
        first_line_len = len(text.split("\n", 1)[0].strip())
        fold_ok = first_line_len <= platform.hook_fold_chars
        fold_color = "#4caf50" if fold_ok else "#ff9800"
        fold_note = f' &nbsp;|&nbsp; <span style="color:{fold_color};font-size:0.8rem;">Hook: {first_line_len}/{platform.hook_fold_chars} fold</span>'
    return f'<span class="{css}">{eff}/{budget} chars</span>{fold_note}'


def render_category_management(platform: PlatformProfile) -> None:
    from post_optimizer.utils import save_all_platform_categories

    all_cats: Dict[str, List[CategoryConfig]] = st.session_state.platform_categories
    categories: List[CategoryConfig] = all_cats.setdefault(
        platform.id,
        [CategoryConfig(**c.model_dump()) for c in platform.default_categories],
    )

    st.subheader(f"{platform.icon} {platform.item_label} Categories")

    with st.expander("➕ Add Weighted Category"):
        cat_name = st.text_input(
            "Name",
            placeholder="e.g., Above-the-Fold Hook",
            key=f"new_cat_name_{platform.id}",
        )
        cat_desc = st.text_area(
            "Description",
            placeholder="What should the evaluator reward or penalize?",
            key=f"new_cat_desc_{platform.id}",
        )
        cat_weight = st.slider(
            "Weight",
            min_value=0.5,
            max_value=3.0,
            value=1.0,
            step=0.1,
            key=f"new_cat_weight_{platform.id}",
        )
        if st.button("Add Category", key=f"add_cat_btn_{platform.id}"):
            if cat_name.strip():
                categories.append(
                    CategoryConfig(
                        name=cat_name.strip(),
                        description=cat_desc.strip(),
                        weight=cat_weight,
                    )
                )
                save_all_platform_categories(all_cats)
                st.rerun()

    if categories:
        for i, cat in enumerate(categories):
            col1, col2 = st.columns([4, 1])
            with col1:
                safe_name = html.escape(cat.name)
                safe_desc = html.escape(cat.description)
                st.markdown(
                    f'<div class="category-item"><strong>{safe_name}</strong> '
                    f"(w={cat.weight:.1f})<br><small>{safe_desc}</small></div>",
                    unsafe_allow_html=True,
                )
            with col2:
                if st.button("✕", key=f"del_{platform.id}_{i}", help="Delete category"):
                    categories.pop(i)
                    save_all_platform_categories(all_cats)
                    st.rerun()
    else:
        st.warning("Add at least one category to enable optimization.")


def render_route_recommendation(rec: Optional[RouteRecommendation]) -> Optional[str]:
    """Render Smart Content Router card; returns platform_id if user clicks 'Apply Anchor'."""
    if rec is None:
        return None
    anchor_prof = get_platform_profile(rec.recommended_anchor)
    cascade_labels = [
        get_platform_profile(pid).short_label for pid in rec.recommended_cascade
    ]
    cascade_str = ", ".join(cascade_labels) if cascade_labels else "None"

    with st.container(border=True):
        st.markdown(
            f"**🧭 Smart Route Suggestion:** Start with **{anchor_prof.name}** "
            f"→ then Cascade to **{cascade_str}**"
        )
        if rec.reasoning:
            rtl_cls = "rtl-box" if is_rtl_text(rec.reasoning) else ""
            st.markdown(
                f'<div class="{rtl_cls}">{html.escape(rec.reasoning)}</div>',
                unsafe_allow_html=True,
            )

        c1, c2 = st.columns([2, 1])
        with c1:
            if st.button(
                f"✅ Switch Anchor to {anchor_prof.short_label}",
                key="apply_route_anchor",
                width="stretch",
            ):
                return rec.recommended_anchor
        with c2:
            if st.button("Dismiss", key="dismiss_route", width="stretch"):
                st.session_state.route_recommendation = None
                st.rerun()
    return None


def render_best_output_display(
    best_content: Union[str, List[str]],
    platform: PlatformProfile,
    original_text: str = "",
    add_numbering: bool = True,
    target_tweet_index: Optional[int] = None,
) -> None:
    if platform.kind == "multi":
        st.subheader(f"Current Best {platform.short_label}")
        if isinstance(best_content, list) and best_content:
            budget = thread_tweet_max_length(
                reserve_numbering=add_numbering and platform.id == "x_thread",
                base_max_chars=platform.max_chars,
            )
            total = len(best_content)
            for idx, part in enumerate(best_content):
                is_target = target_tweet_index == idx
                card_cls = (
                    "thread-card thread-card-target" if is_target else "thread-card"
                )
                rtl_cls = " rtl-box" if is_rtl_text(part) else ""
                label = f"{platform.item_label} {idx + 1}/{total}" + (
                    " — 🎯 Last Refined" if is_target else ""
                )
                st.markdown(
                    f'<div class="{card_cls}">'
                    f'<div style="display:flex;justify-content:space-between;margin-bottom:0.4rem;">'
                    f"<strong>{label}</strong>{_char_badge(part, platform, custom_budget=budget)}</div>"
                    f'<div class="{rtl_cls}">{html.escape(part)}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

            with st.expander(f"📋 Copy Full {platform.name}", expanded=False):
                item_prefix = "Slide" if platform.id == "instagram_carousel" else ""
                st.code(
                    format_thread_for_export(
                        best_content,
                        add_numbering=add_numbering,
                        item_label=item_prefix,
                    ),
                    language=None,
                )
        else:
            st.info(
                f"No optimized {platform.name} yet. Enter your idea above and click **Optimize**."
            )
    else:
        st.subheader(f"Current Best {platform.short_label}")
        if isinstance(best_content, str) and best_content.strip():
            rtl_cls = " rtl-box" if is_rtl_text(best_content) else ""
            st.markdown(
                f'<div class="best-tweet-container">'
                f'<div style="text-align:right;margin-bottom:0.4rem;">{_char_badge(best_content, platform)}</div>'
                f'<div class="{rtl_cls}">{html.escape(best_content)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            with st.expander(f"📋 Copy {platform.item_label}", expanded=False):
                st.code(best_content, language=None)

            if original_text.strip() and original_text.strip() != best_content.strip():
                with st.expander("🔍 Diff vs Original Draft", expanded=False):
                    diff_html = render_word_diff_html(
                        original_text.strip(), best_content.strip()
                    )
                    diff_rtl = " rtl-box" if is_rtl_text(best_content) else ""
                    st.markdown(
                        f'<div class="diff-box{diff_rtl}">{diff_html}</div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.info(
                f"No optimized {platform.name} yet. Enter your idea above and click **Optimize**."
            )


def render_cascade_section(
    anchor_platform: PlatformProfile,
    best_content: Union[str, List[str]],
    active_platforms: List[str],
    cascade_drafts: List[CascadeDraft],
    cascade_usage: TokenUsage,
) -> Tuple[
    Optional[Tuple[List[str], str]], Optional[Tuple[str, Union[str, List[str]]]]
]:
    """
    Render the Any-to-Any Parallel Cascade repurposing bar below the winning Anchor output.
    Returns:
      - cascade_trigger: (selected_target_ids, cascade_lang) if user clicked Generate Cascade
      - deep_opt_trigger: (target_platform_id, drafted_content) if user clicked '🔥 Deep Optimize' on a card
    """
    other_platforms = [pid for pid in active_platforms if pid != anchor_platform.id]
    if not best_content or not other_platforms:
        return None, None

    st.divider()
    st.subheader("⚡ Cascade / Repurpose to Other Platforms (Parallel)")
    st.caption(
        "Generate native drafts for your other active platforms in parallel (1 fast call each), "
        "then click **🔥 Deep Optimize** on any platform you want to polish further."
    )

    rec: Optional[RouteRecommendation] = st.session_state.get("route_recommendation")
    default_targets = (
        [p for p in rec.recommended_cascade if p in other_platforms]
        if rec and rec.recommended_cascade
        else other_platforms[:3]
    )

    col_sel, col_lang, col_btn = st.columns([3, 1.5, 1.5])
    with col_sel:
        selected_targets = st.multiselect(
            "Target platforms to derive:",
            options=other_platforms,
            default=default_targets,
            format_func=lambda pid: get_platform_profile(pid).short_label,
            key=f"cascade_targets_{anchor_platform.id}",
        )
    with col_lang:
        lang_labels = list(LANGUAGE_OPTIONS.keys())
        lang_values = list(LANGUAGE_OPTIONS.values())
        sidebar_lang = st.session_state.get("language", "auto")
        default_lang_idx = (
            lang_values.index(sidebar_lang) if sidebar_lang in lang_values else 0
        )
        lang_choice = st.selectbox(
            "Cascade language:",
            options=lang_labels,
            index=default_lang_idx,
            key=f"cascade_language_select_{sidebar_lang}",
        )
        cascade_lang = LANGUAGE_OPTIONS[lang_choice]
    with col_btn:
        st.write("")
        st.write("")
        trigger_clicked = st.button(
            "⚡ Generate Drafts",
            type="primary",
            width="stretch",
            disabled=len(selected_targets) == 0,
            key="run_cascade_btn",
        )

    cascade_trigger = (selected_targets, cascade_lang) if trigger_clicked else None
    deep_opt_trigger: Optional[Tuple[str, Union[str, List[str]]]] = None

    if cascade_usage and cascade_usage.total_tokens > 0:
        st.caption(f"Cascade Tokens Used: **{cascade_usage.formatted_summary()}**")

    if cascade_drafts:
        for draft in cascade_drafts:
            prof = get_platform_profile(draft.platform_id)
            with st.container(border=True):
                if draft.error:
                    st.markdown(f"**{prof.name}**")
                    st.error(f"⚠️ {draft.error}")
                    continue

                h_col1, h_col2 = st.columns([3, 1])
                with h_col1:
                    st.markdown(f"**{prof.name}** &nbsp; `{draft.char_info}`")
                with h_col2:
                    if st.button(
                        "🔥 Deep Optimize",
                        key=f"deep_opt_{draft.platform_id}",
                        width="stretch",
                        help=f"Switch Anchor to {prof.short_label} and run full Hill-Climbing optimization.",
                    ):
                        deep_opt_trigger = (draft.platform_id, draft.content)

                if draft.kind == "multi" and isinstance(draft.content, list):
                    for idx, part in enumerate(draft.content):
                        rtl_cls = " rtl-box" if is_rtl_text(part) else ""
                        st.markdown(
                            f'<div class="cascade-card{rtl_cls}">'
                            f"<strong>{prof.item_label} {idx + 1}/{len(draft.content)}:</strong><br>"
                            f"{html.escape(part)}</div>",
                            unsafe_allow_html=True,
                        )
                    export_txt = format_thread_for_export(
                        draft.content,
                        add_numbering=True,
                        item_label="Slide" if prof.id == "instagram_carousel" else "",
                    )
                else:
                    text = str(draft.content)
                    rtl_cls = " rtl-box" if is_rtl_text(text) else ""
                    st.markdown(
                        f'<div class="cascade-card{rtl_cls}">{html.escape(text)}</div>',
                        unsafe_allow_html=True,
                    )
                    export_txt = text

                if draft.visual_suggestion:
                    st.info(f"🎨 **Visual Idea:** {draft.visual_suggestion}")

                with st.expander(f"📋 Copy {prof.short_label}", expanded=False):
                    st.code(export_txt, language=None)

    return cascade_trigger, deep_opt_trigger


def render_parallel_angles_panel(parallel_candidates: List[Dict[str, str]]) -> None:
    if not parallel_candidates:
        return
    with st.expander(
        f"⚡ Parallel Multi-Angle Drafts ({len(parallel_candidates)} Angles → MultiChainComparison)",
        expanded=False,
    ):
        for item in parallel_candidates:
            st.markdown(f"**{item.get('angle', 'Angle')}** (`{item.get('chars', '')}`)")
            st.write(item.get("draft", ""))
            st.divider()


def render_rejected_candidate(
    best_content: Union[str, List[str]],
    candidate_content: Union[str, List[str]],
    platform: PlatformProfile,
    target_tweet_index: Optional[int] = None,
) -> None:
    if not candidate_content or candidate_content == best_content:
        return
    with st.expander(
        "🔄 Latest Rejected Attempt (Didn't Beat Best Score)", expanded=False
    ):
        if platform.kind == "multi" and isinstance(candidate_content, list):
            if target_tweet_index is not None and 0 <= target_tweet_index < len(
                candidate_content
            ):
                st.write(
                    f"**Rejected rewrite for {platform.item_label} #{target_tweet_index + 1}:**"
                )
                st.write(candidate_content[target_tweet_index])
            else:
                st.write(
                    format_thread_for_export(candidate_content, add_numbering=True)
                )
        elif isinstance(candidate_content, str):
            st.write(candidate_content)
            st.markdown(
                _char_badge(candidate_content, platform), unsafe_allow_html=True
            )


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
    no_improvement_placeholder.write(
        f"**No Improvement:** {no_improvement_count}/{patience}"
    )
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


def render_latest_evaluation(
    latest_evaluation: EvaluationResult, item_label: str = "Part"
) -> None:
    st.subheader("Latest Evaluation")
    st.caption(
        f"Weighted Score: **{latest_evaluation.weighted_score():.2f}/{MAX_SCORE}**"
    )
    if latest_evaluation.weakest_tweet_index is not None:
        st.info(
            f"🎯 **Weakest {item_label}:** #{latest_evaluation.weakest_tweet_index + 1} — "
            f"{latest_evaluation.weakest_tweet_critique}"
        )
    for ev in latest_evaluation.evaluations:
        with st.expander(f"**{ev.category}: {ev.score}/{MAX_SCORE}**", expanded=False):
            st.write(ev.reasoning)


def render_inspector_panels(
    generator_inputs: Dict[str, Any], evaluator_inputs: Dict[str, Any]
) -> None:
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
            short_name = truncate_category_display(
                cat_name, CATEGORY_DISPLAY_MAX_LENGTH
            )
            data[short_name] = [
                res.evaluations[i].score if i < len(res.evaluations) else None
                for res in scores_history
            ]

        df_categories = pd.DataFrame(data)
        st.line_chart(
            df_categories.set_index("Step"), width="stretch", height=CHART_HEIGHT
        )

        st.subheader("Category Improvements (Start → Best Step)")
        best_step = max(scores_history, key=lambda r: r.weighted_score())
        for i, cat_name in enumerate(recorded_cats):
            if i >= len(best_step.evaluations):
                continue
            initial_score = scores_history[0].evaluations[i].score
            best_cat_score = best_step.evaluations[i].score
            diff = best_cat_score - initial_score
            color = (
                COLOR_SUCCESS
                if diff > 0
                else COLOR_FAILURE
                if diff < 0
                else COLOR_NEUTRAL
            )
            short_cat = html.escape(
                truncate_category_display(cat_name, CATEGORY_IMPROVEMENT_MAX_LENGTH)
            )
            st.markdown(
                f'<div class="category-item">'
                f"<strong>{short_cat}</strong><br>"
                f"Start: {initial_score}/{MAX_SCORE} → Best: {best_cat_score}/{MAX_SCORE} "
                f'<span style="color:{color}">({diff:+d})</span>'
                f"</div>",
                unsafe_allow_html=True,
            )


def render_saved_results_history(records: List[OptimizationRecord]) -> None:
    if not records:
        return
    st.divider()
    with st.expander(f"📚 Saved Winning Results ({len(records)})", expanded=False):
        for rec in records[:20]:
            prof = get_platform_profile(rec.platform_id or rec.mode)
            preview = rec.input_text[:60] + ("..." if len(rec.input_text) > 60 else "")
            tok_str = f" | {rec.total_tokens:,} tok" if rec.total_tokens else ""
            gepa_str = " | 🧠 GEPA" if rec.used_compiled_voice else ""
            with st.expander(
                f"{prof.short_label} | Score {rec.best_score:.2f}{tok_str}{gepa_str} | {rec.timestamp} — {preview}"
            ):
                st.caption(
                    f"Generator: `{rec.generator_model}` | Evaluator: `{rec.evaluator_model}` | Adapter: `{rec.adapter_used}`"
                )
                if isinstance(rec.best_output, list):
                    st.code(
                        format_thread_for_export(rec.best_output, add_numbering=True),
                        language=None,
                    )
                else:
                    st.code(rec.best_output, language=None)


def render_gepa_trainer_tab(
    available_models: Dict[str, str],
    gen_model: str,
    eval_model: str,
    adapter_key: str,
    active_platforms: List[str],
    persona: PersonaPreset,
    language: str,
) -> None:
    from post_optimizer.utils import get_dspy_adapter, get_dspy_lm, get_evaluator_lm

    st.subheader("🧠 Compile & Save Platform Voice Profiles with dspy.GEPA")
    st.markdown(
        "Compile dedicated prompt instructions for **any active platform** (`data/compiled_profiles/<platform>_voice.json`). "
        "Tip: Use **3–8 diverse raw notes** (different topics in your domain) so GEPA generalizes your voice without overfitting."
    )

    gepa_ok, gepa_msg = is_gepa_available()
    if not gepa_ok:
        st.warning(f"⚠️ {gepa_msg}")

    if st.session_state.get("gepa_last_message"):
        st.success(st.session_state.gepa_last_message)

    col_left, col_right = st.columns([2, 1])

    with col_left:
        target_pid = st.selectbox(
            "Target Platform Voice Profile to Compile",
            options=active_platforms,
            format_func=lambda pid: f"{get_platform_profile(pid).name} ({get_profile_info(pid).path})",
            key="gepa_target_platform_select",
        )
        target_prof = get_platform_profile(target_pid)
        active_cats = st.session_state.platform_categories.get(
            target_pid, target_prof.default_categories
        )

        matching_history = [
            rec
            for rec in st.session_state.optimization_history
            if (rec.platform_id or ("x_thread" if rec.mode == "thread" else "x_single"))
            == target_pid
        ]
        use_history = st.checkbox(
            f"Include {len(matching_history)} saved {target_prof.short_label} runs from data/optimization_history.json",
            value=len(matching_history) > 0,
            key="gepa_use_history",
        )

        custom_text = st.text_area(
            "Add diverse raw concepts or past posts (separated by a line with ---):",
            placeholder="Raw idea or post #1...\n\n---\n\nRaw idea or post #2...\n\n---\n\nRaw idea or post #3...",
            height=150,
            key="gepa_custom_examples",
        )

        history_subset = matching_history if use_history else []
        style_examples = parse_style_examples_text(st.session_state.style_examples_text)
        dataset = build_gepa_dataset(
            platform_id=target_pid,
            history_records=history_subset,
            custom_examples_text=custom_text,
            categories=active_cats,
            persona=persona,
            language=language,
            style_examples=style_examples,
        )
        st.caption(
            f"Prepared **{len(dataset)}** training examples (minimum required: {GEPA_MIN_EXAMPLES})."
        )

        model_names = list(available_models.keys())
        model_values = list(available_models.values())
        default_refl_idx = (
            model_values.index(gen_model) if gen_model in model_values else 0
        )

        refl_name = st.selectbox(
            "Reflection LM (analyzes critiques & rewrites instructions)",
            options=model_names,
            index=default_refl_idx,
            key="gepa_reflection_model",
        )
        reflection_model_id = available_models[refl_name]

        budget = st.slider(
            "GEPA Budget (max_metric_calls)",
            min_value=GEPA_MIN_BUDGET,
            max_value=GEPA_MAX_BUDGET,
            value=GEPA_DEFAULT_BUDGET,
            step=2,
            help="With 3 examples, 16–20 calls is enough for 2 full reflection cycles on free OpenRouter models.",
        )

        can_compile = (
            gepa_ok and len(dataset) >= GEPA_MIN_EXAMPLES and len(active_cats) > 0
        )
        if st.button(
            "🧠 Compile & Save Voice Profile",
            type="primary",
            width="stretch",
            disabled=not can_compile,
        ):
            with st.spinner(
                f"Running dspy.GEPA for {target_prof.name} ({budget} metric calls)..."
            ):
                try:
                    gen_lm = get_dspy_lm(
                        gen_model, use_cache=st.session_state.use_cache
                    )
                    eval_lm = get_evaluator_lm(
                        eval_model, use_cache=st.session_state.use_cache
                    )
                    refl_lm = get_dspy_lm(
                        reflection_model_id, temperature=0.8, use_cache=False
                    )
                    adapter = get_dspy_adapter(adapter_key)

                    profile_info, usage = compile_voice_with_gepa(
                        platform_id=target_pid,
                        trainset=dataset,
                        categories=active_cats,
                        generator_lm=gen_lm,
                        evaluator_lm=eval_lm,
                        reflection_lm=refl_lm,
                        adapter=adapter,
                        max_metric_calls=budget,
                    )
                    score_note = ""
                    if (
                        profile_info.baseline_val_score is not None
                        and profile_info.best_val_score is not None
                    ):
                        score_note = f" | Val Score: {profile_info.baseline_val_score:.2f} → **{profile_info.best_val_score:.2f}**"
                    st.session_state.gepa_last_message = (
                        f"✓ Compiled & saved `{profile_info.path}` from {profile_info.num_examples} examples"
                        f"{score_note} | Tokens: **{usage.formatted_summary()}**"
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"GEPA compilation failed: {str(e)}")

    with col_right:
        st.subheader("Saved Profile Status")
        info = get_profile_info(target_pid)
        if info.exists:
            st.success(f"Active profile found: `{info.path}`")
            st.write(f"**Saved:** {info.saved_at or 'Unknown'}")
            st.write(
                f"**Examples:** {info.num_examples} | **Budget:** {info.budget_calls} calls"
            )
            if info.baseline_val_score is not None and info.best_val_score is not None:
                st.write(
                    f"**GEPA Score:** {info.baseline_val_score:.2f} → **{info.best_val_score:.2f}** "
                    f"({info.candidates_explored} candidates)"
                )
            st.write(f"**Reflection LM:** `{info.reflection_model}`")
            if info.learned_instructions:
                with st.expander("📜 Learned Instructions", expanded=True):
                    st.code(info.learned_instructions, language=None)
            if st.button("🗑️ Delete Compiled Profile", width="stretch"):
                delete_compiled_profile(target_pid)
                st.session_state.gepa_last_message = f"Deleted `{info.path}`."
                st.rerun()
        else:
            st.info(
                f"No compiled profile yet at `{info.path}`.\n\n"
                "Add 2+ examples on the left and click **Compile & Save**."
            )
