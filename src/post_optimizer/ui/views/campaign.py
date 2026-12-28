"""Multi-angle Weekly Campaign generator tab view."""


import html
from typing import List, Optional, Tuple, Union

import streamlit as st

from post_optimizer.constants import (
    CAMPAIGN_MAX_ANGLES,
    CAMPAIGN_MIN_ANGLES,
    DEFAULT_CAMPAIGN_ANGLE_IDS,
)
from post_optimizer.core.campaign import (
    CAMPAIGN_ANGLE_PRESETS,
    export_campaign_json,
    export_campaign_markdown,
)
from post_optimizer.models import (
    CampaignPlan,
    RegisterPack,
)
from post_optimizer.platforms import get_platform_profile
from post_optimizer.shared.text import (
    format_thread_for_export,
    is_rtl_text,
)
from post_optimizer.ui.html_renderers import (
    pack_highlight_kwargs,
    render_ai_slop_highlighted_html,
)


def render_campaign_generator_tab(
    active_platforms: List[str],
    default_platform_id: str,
    campaign_plan: Optional[CampaignPlan],
    banned_phrases: Optional[List[str]] = None,
    register_pack: Optional[RegisterPack] = None,
    warmth_level: Optional[str] = None,
    language: Optional[str] = None,
) -> Tuple[Optional[Tuple[str, str, List[str]]], Optional[Tuple[str, Union[str, List[str]]]]]:
    """
    Weekly Multi-Angle Campaign tab: turn one product sheet/note into 3–5 distinct posts.
    Returns:
      (generate_trigger=(brief, platform_id, angle_ids), load_into_studio=(platform_id, content))
    """
    st.subheader("Weekly Multi-Angle Campaign")
    st.markdown(
        "Turn a single product sheet, technical note, or imported source into **3–5 distinct weekly posts** "
        "(Educational, Customer Story, Comparison, Direct Offer, Behind the Scenes) grounded in your Fact Vault."
    )

    if st.session_state.get("_pending_campaign_brief") is not None:
        st.session_state.campaign_brief_input = st.session_state._pending_campaign_brief
        st.session_state._pending_campaign_brief = None

    brief = st.text_area(
        "Product sheet, technical note, or imported brief",
        placeholder="Paste your product launch sheet, release notes, or click 'Send to Campaign' from Import...",
        height=140,
        key="campaign_brief_input",
    )

    c_plat, c_angles = st.columns([1.2, 2.3])
    with c_plat:
        plat_idx = (
            active_platforms.index(default_platform_id)
            if default_platform_id in active_platforms
            else 0
        )
        selected_pid = (
            st.selectbox(
                "Target platform",
                options=active_platforms,
                index=plat_idx,
                format_func=lambda pid: get_platform_profile(pid).name,
                key="campaign_platform_select",
            )
            or default_platform_id
        )
    with c_angles:
        all_angle_ids = list(CAMPAIGN_ANGLE_PRESETS.keys())
        selected_angles = st.multiselect(
            f"Weekly angles (pick {CAMPAIGN_MIN_ANGLES}–{CAMPAIGN_MAX_ANGLES})",
            options=all_angle_ids,
            default=list(DEFAULT_CAMPAIGN_ANGLE_IDS),
            max_selections=CAMPAIGN_MAX_ANGLES,
            format_func=lambda aid: (
                f"{CAMPAIGN_ANGLE_PRESETS[aid].label} ({CAMPAIGN_ANGLE_PRESETS[aid].arabic_label})"
            ),
            key="campaign_angles_multiselect",
        )

    can_gen = bool(brief.strip()) and len(selected_angles) >= CAMPAIGN_MIN_ANGLES
    if len(selected_angles) < CAMPAIGN_MIN_ANGLES:
        st.caption(f"Select at least {CAMPAIGN_MIN_ANGLES} angles to generate a weekly campaign.")

    gen_clicked = st.button(
        f"Generate {len(selected_angles)}-angle weekly campaign",
        type="primary",
        key="run_campaign_gen_btn",
        disabled=not can_gen,
        width="stretch",
    )

    generate_trigger = (
        (brief.strip(), selected_pid, list(selected_angles)) if gen_clicked else None
    )
    load_into_studio: Optional[Tuple[str, Union[str, List[str]]]] = None

    if campaign_plan is not None and campaign_plan.posts:
        prof = get_platform_profile(campaign_plan.platform_id)
        st.divider()
        m_left, m_md, m_json = st.columns([2.6, 1.1, 1.1])
        with m_left:
            usage_str = (
                f" · Usage: {campaign_plan.usage.formatted_summary()}"
                if campaign_plan.usage and campaign_plan.usage.total_tokens > 0
                else ""
            )
            st.markdown(
                f"### {prof.short_label} weekly plan ({len(campaign_plan.posts)} angles){usage_str}"
            )
        with m_md:
            st.download_button(
                "Export Markdown",
                data=export_campaign_markdown(campaign_plan),
                file_name=f"weekly_campaign_{campaign_plan.platform_id}.md",
                mime="text/markdown",
                key="campaign_export_md_btn",
                width="stretch",
            )
        with m_json:
            st.download_button(
                "Export JSON",
                data=export_campaign_json(campaign_plan),
                file_name=f"weekly_campaign_{campaign_plan.platform_id}.json",
                mime="application/json",
                key="campaign_export_json_btn",
                width="stretch",
            )

        camp_hl_kwargs = pack_highlight_kwargs(
            register_pack, warmth_level=warmth_level, language=language
        )
        for idx, item in enumerate(campaign_plan.posts):
            with st.container(border=True):
                h1, h2 = st.columns([3.2, 1.2])
                with h1:
                    meta_tail = f" · `{item.char_info}`" if item.char_info else ""
                    st.markdown(
                        f"**{item.day_suggestion} — {item.angle_label}**{meta_tail}"
                    )
                with h2:
                    if not item.error and item.content:
                        if st.button(
                            "Open in Studio",
                            key=f"campaign_load_studio_{item.angle_id}_{idx}",
                            width="stretch",
                        ):
                            load_into_studio = (campaign_plan.platform_id, item.content)

                if item.error:
                    st.error(item.error)
                    continue

                if item.kind == "multi" and isinstance(item.content, list):
                    slop_found_all: List[str] = []
                    seen_slop_lower: set[str] = set()
                    for p_idx, part in enumerate(item.content):
                        rtl_cls = " rtl-box" if is_rtl_text(part) else ""
                        part_html, part_slop = render_ai_slop_highlighted_html(
                            part, extra_phrases=banned_phrases, **camp_hl_kwargs
                        )
                        for s in part_slop:
                            low = s.lower()
                            if low not in seen_slop_lower:
                                seen_slop_lower.add(low)
                                slop_found_all.append(s)
                        st.markdown(
                            f'<div class="cascade-card{rtl_cls}">'
                            f"<strong>{html.escape(prof.item_label)} {p_idx + 1}/{len(item.content)}:</strong><br>"
                            f"{part_html}</div>",
                            unsafe_allow_html=True,
                        )
                    if slop_found_all:
                        st.markdown(
                            f'<div class="slop-note">AI-slop / drift phrases highlighted: '
                            f"{html.escape(', '.join(slop_found_all))}</div>",
                            unsafe_allow_html=True,
                        )
                    export_txt = format_thread_for_export(
                        item.content,
                        add_numbering=True,
                        item_label="Slide" if prof.id == "instagram_carousel" else "",
                    )
                else:
                    txt = str(item.content)
                    rtl_cls = " rtl-box" if is_rtl_text(txt) else ""
                    body_html, slop_found = render_ai_slop_highlighted_html(
                        txt, extra_phrases=banned_phrases, **camp_hl_kwargs
                    )
                    st.markdown(
                        f'<div class="cascade-card{rtl_cls}">{body_html}</div>',
                        unsafe_allow_html=True,
                    )
                    if slop_found:
                        st.markdown(
                            f'<div class="slop-note">AI-slop / drift phrases highlighted: '
                            f"{html.escape(', '.join(slop_found))}</div>",
                            unsafe_allow_html=True,
                        )
                    export_txt = txt

                if item.visual_suggestion:
                    st.caption(f"Visual direction: {item.visual_suggestion}")

                with st.expander(f"Copy {item.angle_label}", expanded=False):
                    st.code(export_txt, language=None, wrap_lines=True)

    return generate_trigger, load_into_studio
