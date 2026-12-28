"""Telemetry strip, Judge Critique tab, Diff & Score tab, and DSPy Lab inspector views."""


import html
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import streamlit as st

from post_optimizer.constants import (
    CATEGORY_DISPLAY_MAX_LENGTH,
    CATEGORY_IMPROVEMENT_MAX_LENGTH,
    CHART_HEIGHT,
    COLOR_FAILURE,
    COLOR_NEUTRAL,
    COLOR_SUCCESS,
    MAX_SCORE,
)
from post_optimizer.models import (
    EvaluationResult,
    PairwiseMatchup,
    PlatformProfile,
    TokenUsage,
)
from post_optimizer.shared.text import (
    format_thread_for_export,
    is_rtl_text,
    truncate_category_display,
)
from post_optimizer.ui.html_renderers import (
    render_word_diff_html,
)
from post_optimizer.ui.views.preview import char_badge


def render_telemetry_strip(
    iteration_count: int,
    best_score: float,
    no_improvement_count: int,
    patience: int,
    last_temp: float,
    token_usage: TokenUsage,
) -> None:
    """Single clean horizontal telemetry strip for DSPy Lab Mode (replaces broken split div)."""
    items = [
        f'<span class="telemetry-item"><strong>Score</strong>{best_score:.2f}/{MAX_SCORE}</span>',
        f'<span class="telemetry-item"><strong>Steps</strong>{iteration_count}</span>',
        f'<span class="telemetry-item"><strong>Patience</strong>{no_improvement_count}/{patience}</span>',
        f'<span class="telemetry-item"><strong>Temp</strong>{last_temp:.1f}</span>',
        f'<span class="telemetry-item"><strong>Usage</strong>{html.escape(token_usage.formatted_summary())}</span>',
    ]
    st.markdown(
        '<div class="telemetry-strip">' + "".join(items) + "</div>",
        unsafe_allow_html=True,
    )

def render_judge_critique_tab(
    latest_evaluation: Optional[EvaluationResult],
    matchups: Optional[List[PairwiseMatchup]] = None,
    item_label: str = "Part",
    best_content: Union[str, List[str]] = "",
    candidate_content: Union[str, List[str]] = "",
    platform: Optional[PlatformProfile] = None,
    target_tweet_index: Optional[int] = None,
) -> None:
    """Clean Judge Critique tab showing Pairwise tournament matchups + weighted category scores."""
    if not latest_evaluation and not matchups:
        st.info("Run generation to inspect Judge Critique and tournament reasoning.")
        return

    if matchups:
        st.markdown("#### Pairwise tournament matchups")
        for idx, m in enumerate(matchups):
            winner_label = (
                m.candidate_a_label if m.winner == "A" else m.candidate_b_label
            )
            with st.container(border=True):
                st.markdown(
                    f"**Round {idx + 1}:** {m.candidate_a_label} vs {m.candidate_b_label} "
                    f"&rarr; Winner: **{winner_label}**"
                )
                rtl_cls = "rtl-box" if is_rtl_text(m.reasoning) else ""
                st.markdown(
                    f'<div class="{rtl_cls}">{html.escape(m.reasoning)}</div>',
                    unsafe_allow_html=True,
                )

    if latest_evaluation is not None:
        st.markdown("#### Weighted rubric breakdown")
        st.caption(
            f"Weighted Score: **{latest_evaluation.weighted_score():.2f}/{MAX_SCORE}**"
        )
        if latest_evaluation.weakest_tweet_index is not None:
            st.info(
                f"Weakest {item_label}: #{latest_evaluation.weakest_tweet_index + 1} "
                f"({latest_evaluation.weakest_tweet_critique})"
            )
        for ev in latest_evaluation.evaluations:
            with st.expander(f"{ev.category}: {ev.score}/{MAX_SCORE}", expanded=False):
                st.write(ev.reasoning)

    if platform is not None and candidate_content and candidate_content != best_content:
        with st.expander("Latest rejected attempt", expanded=False):
            if platform.kind == "multi" and isinstance(candidate_content, list):
                if target_tweet_index is not None and 0 <= target_tweet_index < len(
                    candidate_content
                ):
                    st.write(
                        f"Rejected rewrite for {platform.item_label} #{target_tweet_index + 1}:"
                    )
                    st.write(candidate_content[target_tweet_index])
                else:
                    st.write(
                        format_thread_for_export(candidate_content, add_numbering=True)
                    )
            elif isinstance(candidate_content, str):
                st.write(candidate_content)
                st.markdown(
                    char_badge(candidate_content, platform), unsafe_allow_html=True
                )

def unique_chart_column_names(raw_names: List[str]) -> List[str]:
    """Ensure truncated category labels never collide in DataFrame columns."""
    seen_counts: Dict[str, int] = {}
    used: set[str] = set()
    result: List[str] = []
    for name in raw_names:
        base = truncate_category_display(name, CATEGORY_DISPLAY_MAX_LENGTH)
        count = seen_counts.get(base, 0) + 1
        candidate = base if count == 1 else f"{base} ({count})"
        while candidate in used:
            count += 1
            candidate = f"{base} ({count})"
        seen_counts[base] = count
        used.add(candidate)
        result.append(candidate)
    return result


_unique_chart_column_names = unique_chart_column_names

def render_diff_and_score_tab(
    original_text: str,
    best_content: Union[str, List[str]],
    scores_history: List[EvaluationResult],
) -> None:
    """Unified Diff & Score tab (single clean chart, newline-preserving diff, unique category keys)."""
    if isinstance(best_content, str) and best_content.strip() and original_text.strip():
        st.markdown("#### Diff vs original input")
        if original_text.strip() == best_content.strip():
            st.caption("Current post matches the original input verbatim.")
        else:
            diff_html = render_word_diff_html(
                original_text.strip(), best_content.strip()
            )
            diff_rtl = " rtl-box" if is_rtl_text(best_content) else ""
            st.markdown(
                f'<div class="diff-box{diff_rtl}">{diff_html}</div>',
                unsafe_allow_html=True,
            )

    if not scores_history:
        if not best_content:
            st.info("No score history recorded yet.")
        return

    st.markdown("#### Score progression")
    weighted_scores = [ev.weighted_score() for ev in scores_history]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Starting score", f"{weighted_scores[0]:.2f}")
    with c2:
        st.metric("Best score", f"{max(weighted_scores):.2f}")
    with c3:
        improvement = max(weighted_scores) - weighted_scores[0]
        st.metric("Best gain", f"{improvement:+.2f}")

    if len(weighted_scores) > 1:
        df_avg = pd.DataFrame(
            {
                "Step": list(range(len(weighted_scores))),
                "Weighted Score": weighted_scores,
            }
        )
        st.line_chart(df_avg.set_index("Step"), width="stretch", height=CHART_HEIGHT)

        recorded_cats = [ev.category for ev in scores_history[0].evaluations]
        col_names = _unique_chart_column_names(recorded_cats)
        data: Dict[str, List[Any]] = {"Step": list(range(len(scores_history)))}
        for i, col_name in enumerate(col_names):
            data[col_name] = [
                res.evaluations[i].score if i < len(res.evaluations) else None
                for res in scores_history
            ]
        df_categories = pd.DataFrame(data)
        st.line_chart(
            df_categories.set_index("Step"), width="stretch", height=CHART_HEIGHT
        )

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
                f"Start: {initial_score}/{MAX_SCORE} &rarr; Best: {best_cat_score}/{MAX_SCORE} "
                f'<span style="color:{color}">({diff:+d})</span>'
                f"</div>",
                unsafe_allow_html=True,
            )

def render_inspector_panels(
    generator_inputs: Dict[str, Any], evaluator_inputs: Dict[str, Any]
) -> None:
    if generator_inputs:
        with st.expander("Generator inputs (last step)", expanded=False):
            st.json(generator_inputs)
    if evaluator_inputs:
        with st.expander("Evaluator inputs (last step)", expanded=False):
            st.json(evaluator_inputs)
