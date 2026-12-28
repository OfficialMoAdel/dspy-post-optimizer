"""Parallel cross-platform Cascade repurposing view."""


import html
from typing import List, Optional, Tuple, Union

import streamlit as st

from post_optimizer.constants import (
    LANGUAGE_OPTIONS,
)
from post_optimizer.models import (
    CascadeDraft,
    PlatformProfile,
    RouteRecommendation,
    TokenUsage,
)
from post_optimizer.platforms import get_platform_profile
from post_optimizer.shared.text import (
    format_thread_for_export,
    is_rtl_text,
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
    """Render Any-to-Any Parallel Cascade inside the Cascade tab."""
    other_platforms = [pid for pid in active_platforms if pid != anchor_platform.id]
    if not best_content:
        st.info("Generate or edit an Anchor post first to repurpose it across other platforms.")
        return None, None
    if not other_platforms:
        st.info("Enable at least one additional platform in DSPy Lab Mode to use Parallel Cascade.")
        return None, None

    st.caption(
        "Repurpose your current (or manually edited) Anchor post into native drafts for other platforms in parallel."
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
            "Target platforms",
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
        lang_choice = (
            st.selectbox(
                "Cascade language",
                options=lang_labels,
                index=default_lang_idx,
                key=f"cascade_language_select_{sidebar_lang}",
            )
            or lang_labels[0]
        )
        cascade_lang = LANGUAGE_OPTIONS[lang_choice]
    with col_btn:
        st.write("")
        st.write("")
        trigger_clicked = st.button(
            "⚡ Generate drafts",
            type="primary",
            width="stretch",
            disabled=len(selected_targets) == 0,
            key="run_cascade_btn",
        )

    cascade_trigger = (selected_targets, cascade_lang) if trigger_clicked else None
    deep_opt_trigger: Optional[Tuple[str, Union[str, List[str]]]] = None

    if cascade_usage and cascade_usage.total_tokens > 0:
        st.caption(f"Cascade usage: **{cascade_usage.formatted_summary()}**")

    if cascade_drafts:
        for draft in cascade_drafts:
            prof = get_platform_profile(draft.platform_id)
            with st.container(border=True):
                if draft.error:
                    st.markdown(f"**{prof.name}**")
                    st.error(f"Error: {draft.error}")
                    continue

                h_col1, h_col2 = st.columns([3, 1.1])
                with h_col1:
                    st.markdown(f"**{prof.name}** &middot; `{draft.char_info}`")
                with h_col2:
                    if st.button(
                        "🔥 Deep Optimize",
                        key=f"deep_opt_{draft.platform_id}",
                        width="stretch",
                        help=f"Switch Anchor to {prof.short_label} and run full optimization.",
                    ):
                        deep_opt_trigger = (draft.platform_id, draft.content)

                if draft.kind == "multi" and isinstance(draft.content, list):
                    for idx, part in enumerate(draft.content):
                        rtl_cls = " rtl-box" if is_rtl_text(part) else ""
                        st.markdown(
                            f'<div class="cascade-card{rtl_cls}">'
                            f"<strong>{html.escape(prof.item_label)} {idx + 1}/{len(draft.content)}:</strong><br>"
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
                    st.info(f"Visual direction: {draft.visual_suggestion}")

                with st.expander(f"📋 Copy {prof.short_label}", expanded=False):
                    st.code(export_txt, language=None)

    return cascade_trigger, deep_opt_trigger
