"""
Modular Streamlit UI components for Content Studio v9.
Designed with editorial restraint, Light/Dark theme harmony, bilingual EN/AR typography,
visual fold-line previews, inline editing, surgical steering chips, and clean tabbed inspection.
"""

import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import streamlit as st

from post_optimizer.constants import (
    CAMPAIGN_MIN_ANGLES,
    CATEGORY_DISPLAY_MAX_LENGTH,
    CATEGORY_IMPROVEMENT_MAX_LENGTH,
    CHART_HEIGHT,
    COLOR_FAILURE,
    COLOR_NEUTRAL,
    COLOR_SUCCESS,
    DEFAULT_CAMPAIGN_ANGLE_IDS,
    DEFAULT_WORKSPACE_ID,
    FACT_VAULT_CATEGORIES,
    GEPA_DEFAULT_BUDGET,
    GEPA_MAX_BUDGET,
    GEPA_MIN_BUDGET,
    GEPA_MIN_EXAMPLES,
    GLOSSARY_KINDS,
    INGEST_MAX_BYTES,
    LANGUAGE_OPTIONS,
    MAX_SCORE,
    OUTCOME_TAG_HIGH,
    OUTCOME_TAG_WEAK,
)
from post_optimizer.core.campaign import (
    CAMPAIGN_ANGLE_PRESETS,
    export_campaign_json,
    export_campaign_markdown,
)
from post_optimizer.core.drift_gate import evaluate_drift, is_colloquial_dialect
from post_optimizer.core.gepa_trainer import (
    build_gepa_dataset,
    compile_voice_with_gepa,
    delete_compiled_profile,
    is_gepa_available,
)
from post_optimizer.core.glossary import merge_glossary_entries
from post_optimizer.core.ingest import (
    IngestError,
    enrich_ingest_with_lm,
    ingest_uploaded_file,
    ingest_url,
)
from post_optimizer.core.pack_extractor import (
    MIN_PERSONAL_PACK_SAMPLES,
    extract_and_save_personal_pack,
    parse_sample_posts,
)
from post_optimizer.core.register_packs import (
    delete_custom_register_pack,
    list_custom_register_pack_ids,
    list_register_packs,
)
from post_optimizer.core.voice_learning import is_real_world_winner
from post_optimizer.helpers import (
    format_thread_for_export,
    is_rtl_text,
    parse_banned_phrases_text,
    parse_style_examples_text,
    platform_effective_length,
    render_ai_slop_highlighted_html,
    render_word_diff_html,
    thread_tweet_max_length,
    truncate_category_display,
)
from post_optimizer.lm_factory import get_dspy_adapter
from post_optimizer.models import (
    CampaignPlan,
    CascadeDraft,
    CategoryConfig,
    EvaluationResult,
    FactVaultEntry,
    GlossaryEntry,
    IngestResult,
    ModelPricing,
    OptimizationRecord,
    PairwiseMatchup,
    PersonaPreset,
    PlatformProfile,
    RegisterPack,
    RouteRecommendation,
    TokenUsage,
    VoiceNudgeStatus,
    VoiceProfileRecord,
    Workspace,
)
from post_optimizer.platforms import STEERING_PRESETS, get_platform_profile
from post_optimizer.ui.cache import (
    cached_get_profile_info,
    get_cached_dspy_lm,
    get_cached_evaluator_lm,
)
from post_optimizer.utils import (
    delete_fact,
    delete_glossary_entry,
    list_facts,
    list_glossary,
    load_optimization_history,
    save_all_platform_categories,
    update_run_feedback,
    upsert_fact,
    upsert_glossary_entry,
    upsert_voice_profile_record,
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
        fold_cls = "char-ok" if fold_ok else "char-warn"
        fold_note = (
            f' &nbsp;&middot;&nbsp; <span class="{fold_cls}">'
            f"Hook {first_line_len}/{platform.hook_fold_chars} before fold</span>"
        )
    return f'<span class="{css}">{eff}/{budget} chars</span>{fold_note}'


def split_at_fold_line(text: str, fold_chars: Optional[int]) -> Tuple[str, str]:
    """
    Split a single-post text at the platform's visual '...see more' cutoff so creators
    immediately see what readers see above the fold.
    """
    if not fold_chars or len(text) <= fold_chars:
        return text, ""
    # Prefer snapping cleanly to a line break or word boundary near fold_chars
    slice_head = text[:fold_chars]
    last_space = max(slice_head.rfind("\n"), slice_head.rfind(" "))
    cut = last_space if last_space > int(fold_chars * 0.55) else fold_chars
    return text[:cut].rstrip(), text[cut:].lstrip()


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
                categories.append(
                    CategoryConfig(
                        name=cat_name.strip(),
                        description=cat_desc.strip(),
                        weight=cat_weight,
                    )
                )
                save_all_platform_categories(all_cats, workspace_id=workspace_id)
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
                    categories.pop(i)
                    save_all_platform_categories(all_cats, workspace_id=workspace_id)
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

        c1, c2 = st.columns([2, 1])
        with c1:
            if st.button(
                f"Switch Anchor to {anchor_prof.short_label}",
                key="apply_route_anchor",
                width="stretch",
            ):
                return rec.recommended_anchor
        with c2:
            if st.button("Dismiss", key="dismiss_route", width="stretch"):
                st.session_state.route_recommendation = None
                st.rerun()
    return None


def _pack_highlight_kwargs(
    register_pack: Optional[RegisterPack],
    *,
    warmth_level: Optional[str] = None,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    if (language or "").strip().lower() == "en":
        return {"anti_bot_patterns": []}
    if register_pack is None:
        return {}
    from post_optimizer.platforms import resolve_effective_dialect

    rules = register_pack.drift_rules
    effective_dialect = resolve_effective_dialect(
        arabic_dialect=register_pack.dialect,
        register_pack=register_pack,
        warmth_level=warmth_level,
    )
    is_colloquial = is_colloquial_dialect(effective_dialect)
    return {
        "anti_bot_patterns": list(rules.anti_bot_patterns) if rules.anti_bot_patterns else None,
        "formal_drift_markers": (
            list(rules.formal_drift_markers)
            if is_colloquial and rules.formal_drift_markers
            else None
        ),
        "over_colloquial_markers": (
            list(rules.over_colloquial_markers) if rules.over_colloquial_markers else None
        ),
    }


def render_preview_workspace(
    best_content: Union[str, List[str]],
    platform: PlatformProfile,
    add_numbering: bool = True,
    target_tweet_index: Optional[int] = None,
    parallel_candidates: Optional[List[Dict[str, str]]] = None,
    selected_angle_index: int = 0,
    steer_disabled: bool = False,
    banned_phrases: Optional[List[str]] = None,
    register_pack: Optional[RegisterPack] = None,
    warmth_level: Optional[str] = None,
    language: Optional[str] = None,
) -> Tuple[Optional[Union[str, List[str]]], Optional[int], Optional[str]]:
    """
    Render the main Preview tab:
    - Native preview card with visual '...see more' fold divider (LinkedIn 210 / IG 125 / FB 240)
    - Top-level 1-click Copy panel & Inline Edit & Save (feeds directly into Cascade)
    - Angle switcher when Pairwise 3-Angle produced multiple valid drafts
    - 1-click Steering Chips bar (including deterministic Lock Hook) for single posts

    Returns:
      (edited_content_if_saved, new_angle_index_if_switched, steering_preset_id_if_clicked)
    """
    saved_edit: Optional[Union[str, List[str]]] = None
    switched_angle_idx: Optional[int] = None
    triggered_steer_id: Optional[str] = None

    has_content = (
        bool(best_content)
        if isinstance(best_content, list)
        else bool(str(best_content or "").strip())
    )
    if not has_content:
        st.info(
            f"Enter your notes above and click Generate to draft your {platform.name}."
        )
        return None, None, None

    # Top action bar: Angle switcher (if multiple valid angles) + Copy + Edit
    valid_angles = [
        c for c in (parallel_candidates or []) if c.get("draft") and c.get("valid", "yes") == "yes"
    ]
    if platform.kind == "single" and len(valid_angles) > 1:
        angle_labels = [
            f"{idx + 1}. {c.get('angle', f'Angle {idx + 1}')}"
            for idx, c in enumerate(valid_angles)
        ]
        safe_idx = min(selected_angle_index, len(angle_labels) - 1)
        picked_label = st.radio(
            "Explore generated angles",
            options=angle_labels,
            index=safe_idx,
            horizontal=True,
            key="angle_switcher_radio",
        )
        picked_idx = angle_labels.index(picked_label)
        if picked_idx != safe_idx:
            switched_angle_idx = picked_idx

    # Action bar right above the preview card (top-level Copy & Inline Edit)
    h_left, h_copy, h_edit = st.columns([3.2, 1.1, 1.1])
    with h_left:
        st.markdown(f"### {platform.short_label} preview")
    with h_copy:
        if st.button(
            "📋 Copy post" if not st.session_state.get("show_copy_box") else "Hide copy",
            key="toggle_copy_box_btn",
            width="stretch",
        ):
            st.session_state.show_copy_box = not st.session_state.get(
                "show_copy_box", False
            )
            st.rerun()
    with h_edit:
        if st.button(
            "✏️ Edit & save" if not st.session_state.get("editing_anchor") else "Cancel edit",
            key="toggle_edit_anchor_btn",
            width="stretch",
        ):
            st.session_state.editing_anchor = not st.session_state.get(
                "editing_anchor", False
            )
            st.rerun()

    # Top-level Copy block (immediately visible on 1 click, not buried at the bottom)
    if st.session_state.get("show_copy_box"):
        if platform.kind == "multi" and isinstance(best_content, list):
            item_prefix = "Slide" if platform.id == "instagram_carousel" else ""
            copy_text = format_thread_for_export(
                best_content, add_numbering=add_numbering, item_label=item_prefix
            )
        else:
            copy_text = str(best_content)
        st.code(copy_text, language=None)

    # Inline Editor Mode
    if st.session_state.get("editing_anchor"):
        if platform.kind == "multi" and isinstance(best_content, list):
            st.caption(
                "Edit any part below. Saved changes immediately become the source of truth for Cascade."
            )
            edited_parts: List[str] = []
            for idx, part in enumerate(best_content):
                val = st.text_area(
                    f"{platform.item_label} {idx + 1}/{len(best_content)}",
                    value=part,
                    height=110,
                    key=f"inline_edit_part_{platform.id}_{idx}",
                )
                edited_parts.append(val.strip())
            if st.button("Save changes", type="primary", key="save_inline_multi_btn"):
                cleaned = [p for p in edited_parts if p]
                if cleaned:
                    saved_edit = cleaned
        else:
            st.caption(
                "Edit directly below. Saved changes immediately become the source of truth for Cascade and Diff."
            )
            edited_str = st.text_area(
                f"Edit {platform.item_label}",
                value=str(best_content),
                height=240,
                key=f"inline_edit_single_{platform.id}",
            )
            if st.button("Save changes", type="primary", key="save_inline_single_btn"):
                if edited_str.strip():
                    saved_edit = edited_str.strip()
        return saved_edit, switched_angle_idx, None

    # Rendered Native Preview (Multi-Part vs Single with Fold Line & AI-Slop / Drift Highlighter)
    hl_kwargs = _pack_highlight_kwargs(
        register_pack, warmth_level=warmth_level, language=language
    )
    if platform.kind == "multi" and isinstance(best_content, list):
        budget = thread_tweet_max_length(
            reserve_numbering=add_numbering and platform.id == "x_thread",
            base_max_chars=platform.max_chars,
        )
        total = len(best_content)
        detected_slop_all: List[str] = []
        for idx, part in enumerate(best_content):
            is_target = target_tweet_index == idx
            card_cls = "thread-card thread-card-target" if is_target else "thread-card"
            rtl_cls = " post-body-rtl" if is_rtl_text(part) else ""
            label = f"{platform.item_label} {idx + 1}/{total}" + (
                " (last refined)" if is_target else ""
            )
            part_html, part_slop = render_ai_slop_highlighted_html(
                part, extra_phrases=banned_phrases, **hl_kwargs
            )
            for s in part_slop:
                if s.lower() not in {x.lower() for x in detected_slop_all}:
                    detected_slop_all.append(s)
            st.markdown(
                f'<div class="{card_cls}">'
                f'<div class="studio-meta-row"><strong>{html.escape(label)}</strong>'
                f'{_char_badge(part, platform, custom_budget=budget)}</div>'
                f'<p class="post-body{rtl_cls}">{part_html}</p>'
                f"</div>",
                unsafe_allow_html=True,
            )
        if detected_slop_all:
            st.markdown(
                f'<div class="slop-note">AI-slop / drift phrases highlighted: '
                f"{html.escape(', '.join(detected_slop_all))}</div>",
                unsafe_allow_html=True,
            )
        drift_rep = evaluate_drift(
            "\n\n".join(best_content),
            register_pack=register_pack,
            warmth_level=warmth_level,
            language=language,
        )
        if drift_rep.errors or drift_rep.warnings:
            msgs = drift_rep.errors + drift_rep.warnings
            cls = "drift-note" if drift_rep.errors else "slop-note"
            st.markdown(
                f'<div class="{cls}">Register Drift Gate: '
                f"{html.escape(' | '.join(msgs))}</div>",
                unsafe_allow_html=True,
            )
    else:
        text = str(best_content)
        rtl_cls = " post-body-rtl" if is_rtl_text(text) else ""
        above_fold, below_fold = split_at_fold_line(text, platform.hook_fold_chars)

        detected_slop: List[str] = []
        if below_fold and platform.hook_fold_chars:
            fold_label = (
                f"··· see more ({platform.hook_fold_chars}-char mobile fold)"
                if platform.id == "linkedin_post"
                else f"··· more ({platform.hook_fold_chars}-char fold)"
            )
            above_html, slop_a = render_ai_slop_highlighted_html(
                above_fold, extra_phrases=banned_phrases, **hl_kwargs
            )
            below_html, slop_b = render_ai_slop_highlighted_html(
                below_fold, extra_phrases=banned_phrases, **hl_kwargs
            )
            for s in slop_a + slop_b:
                if s.lower() not in {x.lower() for x in detected_slop}:
                    detected_slop.append(s)
            body_html = (
                f'<p class="post-body{rtl_cls}">{above_html}</p>'
                f'<div class="fold-divider">{html.escape(fold_label)}</div>'
                f'<p class="post-body post-below-fold{rtl_cls}">{below_html}</p>'
            )
        else:
            full_html, detected_slop = render_ai_slop_highlighted_html(
                text, extra_phrases=banned_phrases, **hl_kwargs
            )
            body_html = f'<p class="post-body{rtl_cls}">{full_html}</p>'

        st.markdown(
            f'<div class="post-canvas">'
            f'<div class="studio-meta-row">'
            f"<span>{html.escape(platform.name)}</span>"
            f"{_char_badge(text, platform)}"
            f"</div>"
            f"{body_html}"
            f"</div>",
            unsafe_allow_html=True,
        )
        if detected_slop:
            st.markdown(
                f'<div class="slop-note">AI-slop / drift phrases highlighted: '
                f"{html.escape(', '.join(detected_slop))}</div>",
                unsafe_allow_html=True,
            )
        drift_rep = evaluate_drift(
            text,
            register_pack=register_pack,
            warmth_level=warmth_level,
            language=language,
        )
        if drift_rep.errors or drift_rep.warnings:
            msgs = drift_rep.errors + drift_rep.warnings
            cls = "drift-note" if drift_rep.errors else "slop-note"
            st.markdown(
                f'<div class="{cls}">Register Drift Gate: '
                f"{html.escape(' | '.join(msgs))}</div>",
                unsafe_allow_html=True,
            )

        # Steering Chips Bar (1-click fast surgical adjustments directly below preview)
        st.caption("Quick surgical steering (1 fast pass preserving your core facts)")
        preset_items = list(STEERING_PRESETS.values())
        row1 = preset_items[:3]
        row2 = preset_items[3:]

        cols1 = st.columns(len(row1))
        for col, preset in zip(cols1, row1):
            with col:
                if st.button(
                    preset.label,
                    key=f"steer_chip_{preset.id}",
                    width="stretch",
                    disabled=steer_disabled,
                ):
                    triggered_steer_id = preset.id

        if row2:
            cols2 = st.columns(len(row2))
            for col, preset in zip(cols2, row2):
                with col:
                    if st.button(
                        preset.label,
                        key=f"steer_chip_{preset.id}",
                        width="stretch",
                        disabled=steer_disabled,
                    ):
                        triggered_steer_id = preset.id

    return saved_edit, switched_angle_idx, triggered_steer_id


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
        lang_choice = st.selectbox(
            "Cascade language",
            options=lang_labels,
            index=default_lang_idx,
            key=f"cascade_language_select_{sidebar_lang}",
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
                    _char_badge(candidate_content, platform), unsafe_allow_html=True
                )


def _unique_chart_column_names(raw_names: List[str]) -> List[str]:
    """Ensure truncated category labels never collide in DataFrame columns."""
    seen: Dict[str, int] = {}
    result: List[str] = []
    for name in raw_names:
        base = truncate_category_display(name, CATEGORY_DISPLAY_MAX_LENGTH)
        count = seen.get(base, 0) + 1
        seen[base] = count
        result.append(base if count == 1 else f"{base} ({count})")
    return result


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
        st.metric("Net gain", f"{improvement:+.2f}", delta=f"{improvement:+.2f}")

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


def render_voice_nudge_banner(
    nudge: VoiceNudgeStatus,
    platform: PlatformProfile,
) -> Optional[str]:
    """
    Calm, non-intrusive Auto-Voice Nudge displayed when 5+ new real winners accumulate
    for the active workspace/platform. Returns 'refresh', 'dismiss', or None.
    """
    if not nudge.should_nudge:
        return None
    dismiss_key = f"{nudge.workspace_id}:{nudge.platform_id}:{nudge.total_winners}"
    if dismiss_key in st.session_state.get("nudge_dismissed_keys", []):
        return None

    with st.container(border=True):
        c_msg, c_act, c_dis = st.columns([3.5, 1.4, 0.9])
        with c_msg:
            st.markdown(
                f"**Voice update ready:** You have **{nudge.new_winners_since_train}** new "
                f"real winner(s) for **{platform.short_label}** ({nudge.total_winners} total). "
                "Refresh your voice profile to lock in your latest edits."
            )
        with c_act:
            if st.button(
                "Refresh voice profile",
                type="primary",
                key=f"voice_nudge_refresh_{nudge.workspace_id}_{nudge.platform_id}",
                width="stretch",
            ):
                return "refresh"
        with c_dis:
            if st.button(
                "Dismiss",
                key=f"voice_nudge_dismiss_{nudge.workspace_id}_{nudge.platform_id}",
                width="stretch",
            ):
                dismissed = list(st.session_state.get("nudge_dismissed_keys", []))
                dismissed.append(dismiss_key)
                st.session_state.nudge_dismissed_keys = dismissed
                return "dismiss"
    return None


def render_run_outcome_bar(
    run_id: Optional[int],
    records: List[OptimizationRecord],
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> None:
    """Compact 1-click outcome tagging bar for the active previewed run."""
    if run_id is None:
        return
    active_rec = next((r for r in records if r.id == run_id), None)
    current_tag = active_rec.outcome_tag if active_rec else None

    c_lbl, c_hi, c_wk = st.columns([2.4, 1.3, 1.1])
    with c_lbl:
        status_note = (
            "Tagged: 🔥 High Engagement"
            if current_tag == OUTCOME_TAG_HIGH
            else (
                "Tagged: 👎 Weak"
                if current_tag == OUTCOME_TAG_WEAK
                else "Rate real-world outcome to train your voice"
            )
        )
        st.caption(status_note)
    with c_hi:
        if st.button(
            "🔥 High Engagement",
            key=f"tag_active_high_{run_id}",
            width="stretch",
            type="primary" if current_tag == OUTCOME_TAG_HIGH else "secondary",
        ):
            update_run_feedback(run_id=run_id, outcome_tag=OUTCOME_TAG_HIGH)
            st.session_state.optimization_history = load_optimization_history(
                workspace_id=workspace_id
            )
            st.session_state.steer_notice = (
                "Marked run as 🔥 High Engagement for future voice learning."
            )
            st.rerun()
    with c_wk:
        if st.button(
            "👎 Weak",
            key=f"tag_active_weak_{run_id}",
            width="stretch",
            type="primary" if current_tag == OUTCOME_TAG_WEAK else "secondary",
        ):
            update_run_feedback(run_id=run_id, outcome_tag=OUTCOME_TAG_WEAK)
            st.session_state.optimization_history = load_optimization_history(
                workspace_id=workspace_id
            )
            st.session_state.steer_notice = (
                "Marked run as 👎 Weak (excluded from voice learning)."
            )
            st.rerun()


def render_saved_results_history(
    records: List[OptimizationRecord],
    export_json_str: Optional[str] = None,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> None:
    """Filterable, searchable, paginated history browser with real-world outcome tags & published edits."""
    if not records and not export_json_str:
        return
    st.divider()
    with st.expander(f"Saved winning results ({len(records)})", expanded=False):
        f_col1, f_col2, f_col3 = st.columns([2, 1.2, 1.1])
        with f_col1:
            query = (
                st.text_input(
                    "Filter saved runs",
                    placeholder="Search by keyword...",
                    key="history_search_query",
                )
                .strip()
                .lower()
            )
        with f_col2:
            platform_opts = ["all"] + sorted(
                {rec.platform_id or rec.mode for rec in records}
            )
            selected_plat = st.selectbox(
                "Platform",
                options=platform_opts,
                format_func=lambda p: "All platforms"
                if p == "all"
                else get_platform_profile(p).short_label,
                key="history_platform_filter",
            )
        with f_col3:
            if export_json_str:
                st.write("")
                st.write("")
                st.download_button(
                    "Export JSON",
                    data=export_json_str,
                    file_name="post_optimizer_backup.json",
                    mime="application/json",
                    key="export_db_json_history_btn",
                    width="stretch",
                )

        filtered = []
        for rec in records:
            pid = rec.platform_id or rec.mode
            if selected_plat != "all" and pid != selected_plat:
                continue
            if query:
                out_str = (
                    " ".join(rec.best_output)
                    if isinstance(rec.best_output, list)
                    else str(rec.best_output)
                )
                human_str = (
                    " ".join(rec.human_final_output)
                    if isinstance(rec.human_final_output, list)
                    else str(rec.human_final_output or "")
                )
                if (
                    query not in rec.input_text.lower()
                    and query not in out_str.lower()
                    and query not in human_str.lower()
                ):
                    continue
            filtered.append(rec)

        st.caption(f"Showing {len(filtered)} of {len(records)} saved run(s).")
        page_size = 15
        total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
        page = (
            st.number_input(
                "Page",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
                key="history_page_num",
            )
            if total_pages > 1
            else 1
        )
        start_idx = (int(page) - 1) * page_size
        page_items = filtered[start_idx : start_idx + page_size]

        for idx_in_page, rec in enumerate(page_items):
            prof = get_platform_profile(rec.platform_id or rec.mode)
            preview = rec.input_text[:60] + (
                "..." if len(rec.input_text) > 60 else ""
            )
            tok_str = f" | {rec.total_tokens:,} tok" if rec.total_tokens else ""
            cost_str = f" | ${rec.cost_usd:.4f}" if rec.cost_usd > 0 else ""
            gepa_str = " | Voice" if rec.used_compiled_voice else ""
            tag_str = (
                " | 🔥 High"
                if rec.outcome_tag == OUTCOME_TAG_HIGH
                else (" | 👎 Weak" if rec.outcome_tag == OUTCOME_TAG_WEAK else "")
            )
            edited_str = " | ✏️ Edited" if rec.human_final_output else ""
            rec_key = rec.id if rec.id is not None else f"row_{start_idx + idx_in_page}"

            with st.expander(
                f"{prof.short_label} | Score {rec.best_score:.2f}{tok_str}{cost_str}{gepa_str}{tag_str}{edited_str} | {rec.timestamp} | {preview}"
            ):
                st.caption(
                    f"Generator: `{rec.generator_model}` | Evaluator: `{rec.evaluator_model}` | Adapter: `{rec.adapter_used}`"
                )
                if isinstance(rec.best_output, list):
                    item_prefix = (
                        "Slide" if prof.id == "instagram_carousel" else ""
                    )
                    st.code(
                        format_thread_for_export(
                            rec.best_output, add_numbering=True, item_label=item_prefix
                        ),
                        language=None,
                        wrap_lines=True,
                    )
                else:
                    st.code(rec.best_output, language=None, wrap_lines=True)

                if rec.id is not None:
                    t_c1, t_c2, _ = st.columns([1.2, 1.0, 2.5])
                    with t_c1:
                        if st.button(
                            "🔥 High Engagement",
                            key=f"hist_high_{rec_key}",
                            width="stretch",
                        ):
                            update_run_feedback(
                                run_id=rec.id, outcome_tag=OUTCOME_TAG_HIGH
                            )
                            st.session_state.optimization_history = (
                                load_optimization_history(workspace_id=workspace_id)
                            )
                            st.rerun()
                    with t_c2:
                        if st.button(
                            "👎 Weak",
                            key=f"hist_weak_{rec_key}",
                            width="stretch",
                        ):
                            update_run_feedback(
                                run_id=rec.id, outcome_tag=OUTCOME_TAG_WEAK
                            )
                            st.session_state.optimization_history = (
                                load_optimization_history(workspace_id=workspace_id)
                            )
                            st.rerun()

                    default_published = (
                        "\n---\n".join(rec.human_final_output)
                        if isinstance(rec.human_final_output, list)
                        else (
                            str(rec.human_final_output)
                            if rec.human_final_output
                            else (
                                "\n---\n".join(rec.best_output)
                                if isinstance(rec.best_output, list)
                                else str(rec.best_output)
                            )
                        )
                    )
                    published_val = st.text_area(
                        "Published / manually edited version (trains your real voice)",
                        value=default_published,
                        height=110,
                        key=f"hist_human_edit_{rec_key}",
                    )
                    if st.button(
                        "Save published version",
                        key=f"hist_save_human_{rec_key}",
                    ):
                        cleaned_pub = published_val.strip()
                        if cleaned_pub:
                            saved_val: Union[str, List[str]] = (
                                [
                                    p.strip()
                                    for p in cleaned_pub.split("\n---\n")
                                    if p.strip()
                                ]
                                if isinstance(rec.best_output, list)
                                else cleaned_pub
                            )
                            update_run_feedback(
                                run_id=rec.id, human_final_output=saved_val
                            )
                            st.session_state.optimization_history = (
                                load_optimization_history(workspace_id=workspace_id)
                            )
                            st.rerun()


def render_fact_vault_tab(
    workspace: Workspace,
    facts: List[FactVaultEntry],
    glossary_entries: Optional[List[GlossaryEntry]] = None,
    register_pack: Optional[RegisterPack] = None,
) -> None:
    """Brand & Fact Vault tab: deterministic factual grounding & banned phrases per workspace."""
    st.subheader(f"Fact Vault — {workspace.name}")
    st.markdown(
        "Store verified product features, pricing, links, DM/contact instructions, audience details, "
        "and strictly banned phrases. Every generation, steering pass, and Cascade draft for this "
        "workspace is grounded in these facts and hard-checked by PostValidator."
    )

    all_banned: List[str] = []
    for entry in facts:
        for bp in entry.banned_phrases:
            if bp.lower() not in {x.lower() for x in all_banned}:
                all_banned.append(bp)

    st.caption(
        f"Active grounding: **{len(facts)}** fact entry(s) · **{len(all_banned)}** banned phrase(s) enforced."
    )

    col_form, col_list = st.columns([1.2, 1.8])

    with col_form:
        st.markdown("#### Add brand fact or banned phrases")
        category = st.selectbox(
            "Category",
            options=FACT_VAULT_CATEGORIES,
            key=f"fv_category_{workspace.id}",
        )
        content = st.text_area(
            "Verified facts",
            placeholder="e.g., Cold brew 20% off every Friday. Order via WhatsApp or DM. Delivery in 48h across Cairo.",
            height=130,
            key=f"fv_content_{workspace.id}",
        )
        banned_raw = st.text_input(
            "Banned phrases (comma-separated, optional)",
            placeholder="e.g., إطلاق العنان, ثورة حقيقية, game-changer, delve",
            key=f"fv_banned_{workspace.id}",
        )
        if st.button(
            "Save to Fact Vault",
            type="primary",
            key=f"fv_save_btn_{workspace.id}",
            width="stretch",
        ):
            parsed_banned = parse_banned_phrases_text(banned_raw)
            if content.strip() or parsed_banned:
                upsert_fact(
                    FactVaultEntry(
                        workspace_id=workspace.id,
                        category=category,
                        content=content.strip(),
                        banned_phrases=parsed_banned,
                    )
                )
                st.session_state.fact_vault_entries = list_facts(workspace.id)
                st.rerun()
            else:
                st.warning("Enter verified facts or at least one banned phrase before saving.")

    with col_list:
        st.markdown("#### Saved workspace facts")
        if not facts:
            st.info(
                "No facts saved for this workspace yet. Add product facts or banned phrases on the left."
            )
        else:
            for entry in facts:
                with st.container(border=True):
                    c_head, c_del = st.columns([4.5, 0.8])
                    with c_head:
                        st.markdown(f"**{entry.category}**")
                    with c_del:
                        if entry.id is not None and st.button(
                            "✕",
                            key=f"fv_del_{workspace.id}_{entry.id}",
                            help="Delete entry",
                        ):
                            delete_fact(entry.id)
                            st.session_state.fact_vault_entries = list_facts(
                                workspace.id
                            )
                            st.rerun()
                    if entry.content:
                        rtl_cls = "rtl-box" if is_rtl_text(entry.content) else ""
                        st.markdown(
                            f'<div class="{rtl_cls}">{html.escape(entry.content)}</div>',
                            unsafe_allow_html=True,
                        )
                    if entry.banned_phrases:
                        st.caption(
                            "Banned phrases: " + ", ".join(entry.banned_phrases)
                        )

    # Phase 4: Preferred Glossary & Code-Switching Manager
    st.divider()
    st.subheader(f"Preferred Glossary & Code-Switching — {workspace.name}")
    ws_glossary = list(glossary_entries or [])
    pack_glossary = list(register_pack.glossary) if register_pack else []
    merged_glossary = merge_glossary_entries(
        pack_entries=pack_glossary, workspace_entries=ws_glossary
    )
    pack_note = (
        f" · Active Register Pack: **{register_pack.name}** ({len(pack_glossary)} defaults)"
        if register_pack
        else ""
    )
    st.caption(
        f"Active terminology rules: **{len(ws_glossary)}** workspace override(s) · "
        f"**{len(merged_glossary)}** total merged rules (top 5 matching terms injected conditionally per post){pack_note}."
    )

    g_form, g_list = st.columns([1.2, 1.8])
    with g_form:
        st.markdown("#### Add preferred term rule")
        g_source = st.text_input(
            "Source term / phrase",
            placeholder="e.g., docker compose, recommend, order",
            key=f"gl_source_{workspace.id}",
        )
        g_target = st.text_input(
            "Preferred output term",
            placeholder="e.g., Docker Compose, يرشّح, طلب",
            key=f"gl_target_{workspace.id}",
        )
        g_variants_raw = st.text_input(
            "Variants (comma-separated, optional)",
            placeholder="e.g., حاويات دوكر, دوكر كومبوز",
            key=f"gl_variants_{workspace.id}",
        )
        g_kind = st.selectbox(
            "Rule type",
            options=GLOSSARY_KINDS,
            key=f"gl_kind_{workspace.id}",
            help="keep_english preserves tech terms in English; prefer_arabic enforces natural Arabic; brand_term locks brand spelling.",
        )
        g_priority = int(
            st.slider(
                "Priority (1–100)",
                min_value=1,
                max_value=100,
                value=80,
                key=f"gl_priority_{workspace.id}",
            )
        )
        if st.button(
            "Save Glossary Term",
            key=f"gl_save_btn_{workspace.id}",
            width="stretch",
        ):
            if g_source.strip() and g_target.strip():
                upsert_glossary_entry(
                    GlossaryEntry(
                        workspace_id=workspace.id,
                        source=g_source.strip(),
                        target=g_target.strip(),
                        variants=parse_banned_phrases_text(g_variants_raw),
                        kind=g_kind,  # type: ignore[arg-type]
                        priority=g_priority,
                    )
                )
                st.session_state.glossary_entries = list_glossary(workspace.id)
                st.rerun()
            else:
                st.warning("Enter both source and target terms before saving.")

    with g_list:
        st.markdown("#### Workspace glossary overrides")
        if not ws_glossary:
            st.info(
                "No custom workspace glossary entries yet. Add overrides on the left or rely on your active Register Pack defaults."
            )
        else:
            for item in ws_glossary:
                with st.container(border=True):
                    c_info, c_del = st.columns([4.5, 0.8])
                    with c_info:
                        st.markdown(
                            f"**[{item.priority}]** `{html.escape(item.source)}` → "
                            f"**{html.escape(item.target)}** *({item.kind})*"
                        )
                        if item.variants:
                            st.caption("Variants: " + ", ".join(item.variants))
                    with c_del:
                        if item.id is not None and st.button(
                            "✕",
                            key=f"gl_del_{workspace.id}_{item.id}",
                            help="Delete glossary term",
                        ):
                            delete_glossary_entry(item.id)
                            st.session_state.glossary_entries = list_glossary(
                                workspace.id
                            )
                            st.rerun()

        if register_pack and register_pack.glossary:
            with st.expander(
                f"Active pack defaults ({register_pack.id} — {len(register_pack.glossary)} terms)",
                expanded=False,
            ):
                for item in register_pack.glossary[:15]:
                    st.caption(
                        f"[{item.priority}] {item.source} → {item.target} ({item.kind})"
                    )


def render_personal_pack_extractor_panel(
    workspace: Workspace,
    gen_model: str,
    adapter_key: str,
    active_platform_id: str,
) -> Optional[str]:
    """
    Zero-friction Personal Dialect Pack extractor inside the Voice tab:
    paste 3–10 past posts or upload a .txt/.md transcript to generate a custom RegisterPack
    JSON saved in `data/register_packs/`. Returns newly bound `pack_id` if user bound it.
    """
    st.subheader("Extract Personal Dialect Pack (3–5 Past Posts)")
    st.markdown(
        "Paste **3 to 10 of your own past posts** (or voice transcripts/notes) separated by `---`. "
        "The engine detects your dialect, warmth level, and recurring English technical/brand terms "
        "and saves a custom **Register Pack** immediately available in the sidebar."
    )

    if st.session_state.get("personal_pack_notice"):
        st.success(st.session_state.personal_pack_notice)
        st.session_state.personal_pack_notice = ""

    bound_pack_id: Optional[str] = None
    col_form, col_saved = st.columns([1.6, 1.1])

    with col_form:
        pack_name = st.text_input(
            "Personal pack name",
            placeholder="e.g., My Founder Voice (Cairo)",
            key=f"pdp_name_{workspace.id}",
        )
        uploaded_samples = st.file_uploader(
            "Or upload .txt / .md file with past posts separated by ---",
            type=["txt", "md"],
            key=f"pdp_upload_{workspace.id}",
        )
        raw_samples = st.text_area(
            "Paste 3–10 past posts separated by a line with ---",
            placeholder="Post 1...\n\n---\n\nPost 2...\n\n---\n\nPost 3...",
            height=170,
            key=f"pdp_samples_{workspace.id}",
        )
        effective_raw = raw_samples
        if uploaded_samples is not None and not raw_samples.strip():
            file_size = getattr(uploaded_samples, "size", None)
            if isinstance(file_size, int) and file_size > INGEST_MAX_BYTES:
                st.warning(
                    f"Uploaded sample file exceeds {INGEST_MAX_BYTES // (1024 * 1024)} MiB limit."
                )
                effective_raw = ""
            else:
                try:
                    raw_upload = uploaded_samples.getvalue()
                    if len(raw_upload) > INGEST_MAX_BYTES:
                        st.warning(
                            f"Uploaded sample file exceeds {INGEST_MAX_BYTES // (1024 * 1024)} MiB limit."
                        )
                        effective_raw = ""
                    else:
                        effective_raw = raw_upload.decode("utf-8", errors="replace")
                except Exception:
                    effective_raw = ""

        parsed_preview = parse_sample_posts(effective_raw)
        st.caption(
            f"Detected **{len(parsed_preview)}** sample post(s) "
            f"(minimum {MIN_PERSONAL_PACK_SAMPLES} required)."
        )

        opt_a, opt_b = st.columns(2)
        with opt_a:
            use_ai_enrich = st.checkbox(
                "Enhance rules with AI (optional)",
                value=False,
                key=f"pdp_use_ai_{workspace.id}",
                help="Unchecked = instant $0 pure-Python extraction; checked = enriches style rules & glossary via your Generator model.",
            )
        with opt_b:
            bind_ws = st.checkbox(
                f"Set as active pack for '{workspace.name}'",
                value=True,
                key=f"pdp_bind_ws_{workspace.id}",
            )

        if st.button(
            "Extract & Save Personal Pack",
            type="primary",
            key=f"pdp_extract_btn_{workspace.id}",
            width="stretch",
            disabled=len(parsed_preview) < MIN_PERSONAL_PACK_SAMPLES or not pack_name.strip(),
        ):
            try:
                lm_instance = None
                adapter_instance = None
                if use_ai_enrich:
                    lm_instance = get_cached_dspy_lm(
                        gen_model, use_cache=st.session_state.use_cache
                    )
                    adapter_instance = get_dspy_adapter(adapter_key)
                result = extract_and_save_personal_pack(
                    pack_name=pack_name.strip(),
                    samples_or_raw_text=parsed_preview,
                    default_platform_id=active_platform_id,
                    use_ai=use_ai_enrich,
                    lm=lm_instance,
                    adapter=adapter_instance,
                )
                st.session_state.personal_pack_notice = (
                    f"Saved Personal Dialect Pack '{result.pack.name}' (`{result.pack.id}`) — "
                    f"dialect={result.detected_dialect}, warmth={result.detected_warmth}, "
                    f"{len(result.pack.seed_corpus)} seeds, {len(result.pack.glossary)} glossary terms."
                )
                if bind_ws:
                    bound_pack_id = result.pack.id
                else:
                    st.rerun()
            except Exception as exc:
                st.error(f"Personal pack extraction failed: {exc}")

    with col_saved:
        st.markdown("#### Saved custom packs")
        custom_ids = list_custom_register_pack_ids()
        custom_packs = [p for p in list_register_packs() if p.id in custom_ids]
        if not custom_packs:
            st.info(
                "No custom Personal Dialect Packs yet. Paste 3–5 past posts on the left to build one."
            )
        else:
            for cp in custom_packs:
                with st.container(border=True):
                    c_head, c_del = st.columns([4.2, 0.9])
                    with c_head:
                        st.markdown(f"**{html.escape(cp.name)}**")
                        st.caption(
                            f"`{cp.id}` · {cp.dialect} · {cp.warmth_level} · "
                            f"{len(cp.seed_corpus)} seeds · {len(cp.glossary)} terms"
                        )
                    with c_del:
                        if st.button(
                            "✕",
                            key=f"pdp_del_{cp.id}",
                            help=f"Delete custom pack {cp.id}",
                        ):
                            delete_custom_register_pack(cp.id)
                            if st.session_state.get("register_pack_id") == cp.id:
                                st.session_state.register_pack_id = ""
                                st.session_state["_pending_register_pack_id"] = ""
                            st.session_state.personal_pack_notice = (
                                f"Deleted custom pack `{cp.id}`."
                            )
                            st.rerun()

    st.divider()
    return bound_pack_id


def render_gepa_trainer_tab(
    available_models: Dict[str, str],
    gen_model: str,
    eval_model: str,
    adapter_key: str,
    active_platforms: List[str],
    persona: PersonaPreset,
    language: str,
    arabic_dialect: str = "professional_modern",
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    fact_vault_text: str = "",
    banned_phrases: Optional[List[str]] = None,
) -> None:
    """GEPA Voice Profile compiler tab without leaking raw OS filesystem paths."""
    st.subheader("Compile platform voice profiles with dspy.GEPA")
    st.markdown(
        "Compile dedicated prompt instructions for any active platform. "
        "Provide **3 to 8 diverse raw notes** separated by a line with `---` so GEPA generalizes your voice."
    )

    gepa_ok, gepa_msg = is_gepa_available()
    if not gepa_ok:
        st.warning(gepa_msg)

    if st.session_state.get("gepa_last_message"):
        st.success(st.session_state.gepa_last_message)

    col_left, col_right = st.columns([2, 1])

    with col_left:
        target_pid = st.selectbox(
            "Target platform voice profile",
            options=active_platforms,
            format_func=lambda pid: get_platform_profile(pid).name,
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
            and rec.outcome_tag != OUTCOME_TAG_WEAK
        ]
        real_winners_count = sum(
            1 for rec in matching_history if is_real_world_winner(rec)
        )
        use_history = st.checkbox(
            f"Include {len(matching_history)} saved {target_prof.short_label} runs "
            f"({real_winners_count} human-edited / high-engagement winners)",
            value=len(matching_history) > 0,
            key="gepa_use_history",
        )

        custom_text = st.text_area(
            "Add diverse raw concepts or past posts (separated by a line with ---)",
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
            arabic_dialect=arabic_dialect,
            style_examples=style_examples,
            fact_vault_text=fact_vault_text,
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
            "Reflection LM",
            options=model_names,
            index=default_refl_idx,
            key="gepa_reflection_model",
        )
        reflection_model_id = available_models[refl_name]

        budget = st.slider(
            "GEPA budget (max_metric_calls)",
            min_value=GEPA_MIN_BUDGET,
            max_value=GEPA_MAX_BUDGET,
            value=GEPA_DEFAULT_BUDGET,
            step=2,
        )

        can_compile = (
            gepa_ok and len(dataset) >= GEPA_MIN_EXAMPLES and len(active_cats) > 0
        )
        if st.button(
            "Compile & save voice profile",
            type="primary",
            width="stretch",
            disabled=not can_compile,
        ):
            with st.spinner(
                f"Running dspy.GEPA for {target_prof.name} ({budget} metric calls)..."
            ):
                try:
                    gen_lm = get_cached_dspy_lm(
                        gen_model, use_cache=st.session_state.use_cache
                    )
                    eval_lm = get_cached_evaluator_lm(
                        eval_model, use_cache=st.session_state.use_cache
                    )
                    refl_lm = get_cached_dspy_lm(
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
                        workspace_id=workspace_id,
                        banned_phrases=banned_phrases,
                    )
                    trained_count = max(
                        profile_info.num_examples + profile_info.val_examples,
                        real_winners_count,
                    )
                    upsert_voice_profile_record(
                        VoiceProfileRecord(
                            workspace_id=workspace_id,
                            platform_id=target_pid,
                            dialect=arabic_dialect,
                            strategy="gepa",
                            artifact_path=profile_info.path,
                            val_metrics={
                                "baseline_val_score": profile_info.baseline_val_score,
                                "best_val_score": profile_info.best_val_score,
                                "eval_split_label": profile_info.eval_split_label,
                                "val_examples": profile_info.val_examples,
                                "candidates_explored": profile_info.candidates_explored,
                                "budget_calls": profile_info.budget_calls,
                            },
                            trained_on_count=trained_count,
                            updated_at=profile_info.saved_at,
                        )
                    )
                    score_note = ""
                    if (
                        profile_info.baseline_val_score is not None
                        and profile_info.best_val_score is not None
                    ):
                        score_note = (
                            f" | {profile_info.eval_split_label}: "
                            f"{profile_info.baseline_val_score:.2f} -> **{profile_info.best_val_score:.2f}**"
                        )
                    profile_file = Path(profile_info.path).name
                    st.session_state.gepa_last_message = (
                        f"Compiled & saved `{profile_file}` ({profile_info.num_examples} train"
                        + (
                            f" / {profile_info.val_examples} val"
                            if profile_info.val_examples > 0
                            else ""
                        )
                        + f"){score_note} | Usage: **{usage.formatted_summary()}**"
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"GEPA compilation failed: {str(e)}")

    with col_right:
        st.subheader("Saved profile status")
        info = cached_get_profile_info(target_pid, workspace_id=workspace_id)
        profile_name = Path(info.path).name
        if info.exists:
            st.success(f"Active profile: `{profile_name}`")
            st.write(f"**Saved:** {info.saved_at or 'Unknown'}")
            split_txt = (
                f"{info.num_examples} train / {info.val_examples} holdout val"
                if info.val_examples > 0
                else f"{info.num_examples} train"
            )
            st.write(
                f"**Examples:** {split_txt} | **Budget:** {info.budget_calls} calls"
            )
            if info.baseline_val_score is not None and info.best_val_score is not None:
                st.write(
                    f"**{info.eval_split_label}:** {info.baseline_val_score:.2f} -> **{info.best_val_score:.2f}** "
                    f"({info.candidates_explored} candidates)"
                )
            st.write(f"**Reflection LM:** `{info.reflection_model}`")
            if info.learned_instructions:
                with st.expander("Learned instructions", expanded=True):
                    st.code(info.learned_instructions, language=None, wrap_lines=True)
            if st.button("Delete compiled profile", width="stretch"):
                delete_compiled_profile(target_pid, workspace_id=workspace_id)
                st.session_state.gepa_last_message = f"Deleted `{profile_name}`."
                st.rerun()
        else:
            st.info(
                f"No compiled profile yet (`{profile_name}`). "
                "Add 2+ examples on the left and click Compile & save."
            )


def render_ingest_panel(
    workspace: Workspace,
    gen_model: str,
    adapter_key: str,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Zero-Friction Content Ingest panel (URL / Markdown / Obsidian / PDF).
    Returns (text_for_studio_composer, text_for_weekly_campaign) when user clicks a transfer button.
    """
    studio_payload: Optional[str] = None
    campaign_payload: Optional[str] = None

    with st.expander(
        "Import from link or file (Article / GitHub / YouTube / Obsidian .md / PDF)",
        expanded=bool(st.session_state.get("last_ingest_result")),
    ):
        col_url, col_file = st.columns([1.3, 1.2])
        with col_url:
            url_val = st.text_input(
                "Paste public URL",
                placeholder="https://github.com/owner/repo or article / YouTube URL...",
                key="ingest_url_input",
            )
        with col_file:
            uploaded = st.file_uploader(
                "Or upload Markdown / Obsidian / PDF",
                type=["md", "markdown", "txt", "pdf"],
                key="ingest_file_uploader",
            )

        c_ai, c_go, c_clr = st.columns([2.0, 1.3, 0.9])
        with c_ai:
            use_llm_facts = st.checkbox(
                "Refine facts with AI (uses 1 fast LM call)",
                value=False,
                key="ingest_use_llm_checkbox",
            )
        with c_go:
            import_clicked = st.button(
                "Import & extract facts",
                type="primary",
                key="run_ingest_btn",
                width="stretch",
                disabled=not (bool(url_val.strip()) or uploaded is not None),
            )
        with c_clr:
            if st.session_state.get("last_ingest_result") is not None:
                if st.button("Clear", key="clear_ingest_btn", width="stretch"):
                    st.session_state.last_ingest_result = None
                    st.rerun()

        if import_clicked:
            with st.spinner("Importing source and extracting verified facts..."):
                try:
                    if uploaded is not None:
                        res = ingest_uploaded_file(
                            filename=uploaded.name,
                            raw_bytes=uploaded.getvalue(),
                        )
                    else:
                        res = ingest_url(url_val.strip())

                    if use_llm_facts:
                        lm = get_cached_dspy_lm(
                            gen_model, use_cache=st.session_state.use_cache
                        )
                        res = enrich_ingest_with_lm(
                            res,
                            lm=lm,
                            adapter=get_dspy_adapter(adapter_key),
                            pricing_map=pricing_map,
                        )

                    st.session_state.last_ingest_result = res
                    st.rerun()
                except (IngestError, Exception) as exc:
                    st.error(f"Import failed: {exc}")

        current_res: Optional[IngestResult] = st.session_state.get("last_ingest_result")
        if current_res is not None:
            st.markdown(
                f"**Imported ({current_res.source_type}):** {html.escape(current_res.title or current_res.source_ref)}"
            )
            if current_res.tags:
                st.caption("Tags: " + ", ".join(f"#{t}" for t in current_res.tags))
            for warn in current_res.warnings:
                st.warning(warn)

            if current_res.extracted_facts:
                st.caption(
                    f"Extracted **{len(current_res.extracted_facts)}** grounded fact candidate(s):"
                )
                for fact in current_res.extracted_facts[:8]:
                    st.markdown(f"- **{fact.category}:** {html.escape(fact.content)}")

            a1, a2, a3 = st.columns([1.2, 1.3, 1.3])
            with a1:
                if st.button(
                    "Use in Studio",
                    key="ingest_send_studio_btn",
                    width="stretch",
                ):
                    studio_payload = current_res.summary or current_res.raw_text[:1200]
            with a2:
                if st.button(
                    "Send to Campaign",
                    key="ingest_send_campaign_btn",
                    width="stretch",
                ):
                    campaign_payload = current_res.summary or current_res.raw_text[:2000]
            with a3:
                if st.button(
                    f"Save {len(current_res.extracted_facts)} fact(s) to Vault",
                    key="ingest_save_facts_btn",
                    width="stretch",
                    disabled=len(current_res.extracted_facts) == 0,
                ):
                    existing = {
                        (f.category, f.content.strip().lower())
                        for f in list_facts(workspace.id)
                    }
                    saved_n = 0
                    for cand in current_res.extracted_facts:
                        key = (cand.category, cand.content.strip().lower())
                        if key not in existing:
                            upsert_fact(
                                FactVaultEntry(
                                    workspace_id=workspace.id,
                                    category=cand.category,
                                    content=cand.content.strip(),
                                    banned_phrases=[],
                                )
                            )
                            existing.add(key)
                            saved_n += 1
                    st.session_state.fact_vault_entries = list_facts(workspace.id)
                    st.session_state.steer_notice = (
                        f"Saved {saved_n} new fact(s) to '{workspace.name}' Fact Vault."
                    )
                    st.rerun()

    return studio_payload, campaign_payload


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
        selected_pid = st.selectbox(
            "Target platform",
            options=active_platforms,
            index=plat_idx,
            format_func=lambda pid: get_platform_profile(pid).name,
            key="campaign_platform_select",
        )
    with c_angles:
        all_angle_ids = list(CAMPAIGN_ANGLE_PRESETS.keys())
        selected_angles = st.multiselect(
            f"Weekly angles (pick {CAMPAIGN_MIN_ANGLES}–5)",
            options=all_angle_ids,
            default=list(DEFAULT_CAMPAIGN_ANGLE_IDS),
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

                camp_hl_kwargs = _pack_highlight_kwargs(
                    register_pack, warmth_level=warmth_level, language=language
                )
                if item.kind == "multi" and isinstance(item.content, list):
                    for p_idx, part in enumerate(item.content):
                        rtl_cls = " rtl-box" if is_rtl_text(part) else ""
                        part_html, _ = render_ai_slop_highlighted_html(
                            part, extra_phrases=banned_phrases, **camp_hl_kwargs
                        )
                        st.markdown(
                            f'<div class="cascade-card{rtl_cls}">'
                            f"<strong>{html.escape(prof.item_label)} {p_idx + 1}/{len(item.content)}:</strong><br>"
                            f"{part_html}</div>",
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
