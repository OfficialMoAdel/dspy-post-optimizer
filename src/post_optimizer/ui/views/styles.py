"""Editorial CSS theme, header, rubric management, and Smart Route banner views."""


import html
from typing import Dict, List, Optional

import streamlit as st

from post_optimizer.constants import (
    DEFAULT_WORKSPACE_ID,
    ERROR_SAVE_CATEGORIES,
)
from post_optimizer.models import (
    CategoryConfig,
    PlatformProfile,
    RouteRecommendation,
)
from post_optimizer.platforms import get_platform_profile
from post_optimizer.services.workspaces import (
    save_platform_rubrics as save_all_platform_categories,
)
from post_optimizer.shared.text import (
    is_rtl_text,
)


def render_custom_css() -> None:
    """Inject editorial Light/Dark-harmonious CSS with strict 3-size body scale & bilingual fonts."""
    st.markdown(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
        <style>
            :root {
                --studio-accent: #2563EB;
                --studio-accent-soft: color-mix(in srgb, #2563EB 10%, transparent);
                --studio-border: color-mix(in srgb, var(--text-color) 13%, transparent);
                --studio-surface: var(--secondary-background-color);
                --studio-muted: color-mix(in srgb, var(--text-color) 64%, transparent);
                --studio-ok: #15803D;
                --studio-warn: #D97706;
                --studio-err: #DC2626;
                --text-heading: 1.125rem;
                --text-body: 0.96875rem;
                --text-sm: 0.84375rem;
                --studio-font: "Plus Jakarta Sans", "IBM Plex Sans Arabic", -apple-system, BlinkMacSystemFont, sans-serif;
            }

            html, body, .stApp {
                font-family: var(--studio-font);
            }

            .stApp :where(h1, h2, h3, h4, h5, h6, p, li, label, input, textarea, button, select) {
                font-family: var(--studio-font);
            }

            [data-testid="stIconMaterial"],
            .material-symbols-rounded,
            .material-icons {
                font-family: "Material Symbols Rounded", "Material Icons" !important;
            }

            .block-container {
                padding-top: 1.75rem;
                padding-bottom: 3rem;
                max-width: 1180px;
            }

            .studio-masthead {
                display: flex;
                align-items: baseline;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 0.5rem 1.25rem;
                padding-bottom: 0.9rem;
                margin-bottom: 1.15rem;
                border-bottom: 1px solid var(--studio-border);
            }
            .studio-title {
                margin: 0;
                font-size: 1.75rem;
                font-weight: 700;
                letter-spacing: -0.03em;
                line-height: 1.15;
                color: var(--text-color);
            }
            .studio-subtitle {
                margin: 0;
                font-size: var(--text-sm);
                color: var(--studio-muted);
                line-height: 1.4;
            }

            .studio-meta-row {
                display: flex;
                align-items: center;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 0.5rem;
                font-size: var(--text-sm);
                color: var(--studio-muted);
                font-variant-numeric: tabular-nums;
                margin-bottom: 0.6rem;
            }

            .post-canvas {
                background-color: var(--studio-surface);
                border: 1px solid var(--studio-border);
                border-left: 3px solid var(--studio-accent);
                border-radius: 10px;
                padding: 1.35rem 1.5rem;
                margin: 0.5rem 0 0.85rem 0;
                transition: border-color 180ms cubic-bezier(0.22, 1, 0.36, 1);
            }
            .post-body {
                font-size: var(--text-body);
                line-height: 1.68;
                color: var(--text-color);
                white-space: pre-wrap;
                max-width: 68ch;
                margin: 0;
            }
            .post-body-rtl {
                direction: rtl;
                text-align: right;
                margin-left: auto;
            }

            .fold-divider {
                display: flex;
                align-items: center;
                gap: 0.65rem;
                margin: 0.85rem 0;
                font-size: var(--text-sm);
                font-weight: 500;
                color: var(--studio-warn);
                font-variant-numeric: tabular-nums;
                user-select: none;
            }
            .fold-divider::before,
            .fold-divider::after {
                content: "";
                flex: 1;
                height: 1px;
                border-top: 1px dashed color-mix(in srgb, #D97706 55%, transparent);
            }
            .post-below-fold {
                opacity: 0.88;
            }

            .thread-card {
                background-color: var(--studio-surface);
                border: 1px solid var(--studio-border);
                border-left: 3px solid var(--studio-accent);
                border-radius: 8px;
                padding: 1.05rem 1.25rem;
                margin: 0.6rem 0;
                transition: border-color 180ms cubic-bezier(0.22, 1, 0.36, 1);
            }
            .thread-card-target {
                border-left-color: var(--studio-warn);
            }

            .cascade-card {
                background-color: var(--studio-surface);
                border: 1px solid var(--studio-border);
                border-radius: 8px;
                padding: 1.05rem 1.25rem;
                margin: 0.5rem 0;
                font-size: var(--text-body);
                line-height: 1.62;
                white-space: pre-wrap;
                color: var(--text-color);
            }

            .category-item {
                background-color: var(--studio-surface);
                border: 1px solid var(--studio-border);
                border-left: 3px solid var(--studio-accent);
                padding: 0.65rem 0.9rem;
                margin: 0.4rem 0;
                border-radius: 6px;
                font-size: var(--text-sm);
                line-height: 1.45;
                color: var(--text-color);
            }

            .rtl-box {
                direction: rtl;
                text-align: right;
            }

            .char-ok {
                color: var(--studio-ok);
                font-weight: 600;
                font-size: var(--text-sm);
                font-variant-numeric: tabular-nums;
            }
            .char-warn {
                color: var(--studio-warn);
                font-weight: 600;
                font-size: var(--text-sm);
                font-variant-numeric: tabular-nums;
            }
            .char-over {
                color: var(--studio-err);
                font-weight: 700;
                font-size: var(--text-sm);
                font-variant-numeric: tabular-nums;
            }

            .diff-box {
                background-color: var(--studio-surface);
                border: 1px solid var(--studio-border);
                padding: 1.15rem 1.35rem;
                border-radius: 8px;
                font-size: var(--text-body);
                line-height: 1.72;
                white-space: pre-wrap;
                color: var(--text-color);
            }
            .diff-del {
                background-color: color-mix(in srgb, #DC2626 18%, transparent);
                text-decoration: line-through;
                padding: 0 3px;
                border-radius: 3px;
            }
            .diff-add {
                background-color: color-mix(in srgb, #15803D 18%, transparent);
                padding: 0 3px;
                border-radius: 3px;
            }

            .slop-mark {
                background-color: color-mix(in srgb, #D97706 24%, transparent);
                color: inherit;
                border-bottom: 1.5px solid #D97706;
                padding: 0 2px;
                border-radius: 3px;
            }
            .bot-pattern-mark {
                background-color: color-mix(in srgb, #DC2626 20%, transparent);
                color: inherit;
                border-bottom: 1.5px solid #DC2626;
                padding: 0 2px;
                border-radius: 3px;
            }
            .drift-mark {
                background-color: color-mix(in srgb, #2563EB 18%, transparent);
                color: inherit;
                border-bottom: 1.5px dashed #2563EB;
                padding: 0 2px;
                border-radius: 3px;
            }
            .colloquial-mark {
                background-color: color-mix(in srgb, #9333EA 16%, transparent);
                color: inherit;
                border-bottom: 1.5px dotted #9333EA;
                padding: 0 2px;
                border-radius: 3px;
            }
            .slop-note {
                margin-top: 0.35rem;
                margin-bottom: 0.45rem;
                font-size: var(--text-sm);
                color: var(--studio-warn);
                line-height: 1.45;
            }
            .drift-note {
                margin-top: 0.15rem;
                margin-bottom: 0.75rem;
                font-size: var(--text-sm);
                color: var(--studio-err);
                line-height: 1.45;
            }

            .telemetry-strip {
                display: flex;
                flex-wrap: wrap;
                gap: 1.25rem;
                padding: 0.7rem 1rem;
                background-color: var(--studio-surface);
                border: 1px solid var(--studio-border);
                border-radius: 8px;
                font-size: var(--text-sm);
                font-variant-numeric: tabular-nums;
                color: var(--text-color);
                margin-bottom: 0.75rem;
            }
            .telemetry-item strong {
                color: var(--studio-muted);
                font-weight: 500;
                margin-right: 0.3rem;
            }

            @media (prefers-reduced-motion: reduce) {
                .post-canvas, .thread-card {
                    transition: none;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

def render_main_header(
    studio_mode: str = "creator",
    workspace_name: str = "",
) -> None:
    """Compact architectural masthead opening directly into the live workspace."""
    ws_prefix = f"{workspace_name} · " if workspace_name else ""
    mode_desc = (
        f"{ws_prefix}Platform-native drafting, inline editing, and instant repurposing for English and Arabic."
        if studio_mode == "creator"
        else f"{ws_prefix}DSPy Lab Mode active: full model, adapter, rubric, and telemetry controls enabled."
    )
    st.markdown(
        f'<header class="studio-masthead">'
        f'<h1 class="studio-title">Content Studio</h1>'
        f'<p class="studio-subtitle">{html.escape(mode_desc)}</p>'
        f"</header>",
        unsafe_allow_html=True,
    )

def render_category_management(
    platform: PlatformProfile,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> None:
    all_cats: Dict[str, List[CategoryConfig]] = st.session_state.platform_categories
    categories: List[CategoryConfig] = all_cats.setdefault(
        platform.id,
        [CategoryConfig(**c.model_dump()) for c in platform.default_categories],
    )

    st.subheader(f"{platform.item_label} rubric")

    with st.expander("Add weighted category"):
        cat_name = st.text_input(
            "Name",
            placeholder="e.g., Above-the-Fold Hook",
            key=f"new_cat_name_{workspace_id}_{platform.id}",
        )
        cat_desc = st.text_area(
            "Description",
            placeholder="What should the judge reward or penalize?",
            key=f"new_cat_desc_{workspace_id}_{platform.id}",
        )
        cat_weight = st.slider(
            "Weight",
            min_value=0.5,
            max_value=3.0,
            value=1.0,
            step=0.1,
            key=f"new_cat_weight_{workspace_id}_{platform.id}",
        )
        if st.button("Add category", key=f"add_cat_btn_{workspace_id}_{platform.id}"):
            if cat_name.strip():
                updated_list = list(categories)
                updated_list.append(
                    CategoryConfig(
                        name=cat_name.strip(),
                        description=cat_desc.strip(),
                        weight=cat_weight,
                    )
                )
                updated_all = {**all_cats, platform.id: updated_list}
                try:
                    save_all_platform_categories(updated_all, workspace_id=workspace_id)
                except Exception as exc:
                    st.error(f"{ERROR_SAVE_CATEGORIES}: {exc}")
                else:
                    st.session_state.platform_categories = updated_all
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
                if st.button(
                    "✕",
                    key=f"del_{workspace_id}_{platform.id}_{i}",
                    help="Delete category",
                ):
                    updated_list = [c for idx, c in enumerate(categories) if idx != i]
                    updated_all = {**all_cats, platform.id: updated_list}
                    try:
                        save_all_platform_categories(updated_all, workspace_id=workspace_id)
                    except Exception as exc:
                        st.error(f"{ERROR_SAVE_CATEGORIES}: {exc}")
                    else:
                        st.session_state.platform_categories = updated_all
                        st.rerun()
    else:
        st.warning("Add at least one category to enable generation.")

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
            f"**Smart Route suggestion:** Start with **{anchor_prof.name}**, "
            f"then repurpose to **{cascade_str}**"
        )
        if rec.reasoning:
            rtl_cls = "rtl-box" if is_rtl_text(rec.reasoning) else ""
            st.markdown(
                f'<div class="{rtl_cls}">{html.escape(rec.reasoning)}</div>',
                unsafe_allow_html=True,
            )

        chosen_anchor: Optional[str] = None
        c1, c2 = st.columns([2, 1])
        with c1:
            if st.button(
                f"Switch Anchor to {anchor_prof.short_label}",
                key="apply_route_anchor",
                width="stretch",
            ):
                chosen_anchor = rec.recommended_anchor
        with c2:
            if st.button("Dismiss", key="dismiss_route", width="stretch"):
                st.session_state.route_recommendation = None
                st.rerun()
        return chosen_anchor
    return None
