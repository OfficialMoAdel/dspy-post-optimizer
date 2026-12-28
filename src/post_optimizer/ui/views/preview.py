"""Post preview workspace with visual fold line, inline editing, angle switcher, and steering chips."""


import html
from typing import Any, Dict, List, Optional, Tuple, Union

import streamlit as st

from post_optimizer.core.drift_gate import evaluate_drift
from post_optimizer.models import (
    PlatformProfile,
    RegisterPack,
)
from post_optimizer.platforms import STEERING_PRESETS
from post_optimizer.shared.rubrics import platform_effective_length
from post_optimizer.shared.text import (
    format_thread_for_export,
    is_rtl_text,
    thread_tweet_max_length,
)
from post_optimizer.ui.html_renderers import (
    pack_highlight_kwargs,
    render_ai_slop_highlighted_html,
)


def char_badge(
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


_char_badge = char_badge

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

def _pack_highlight_kwargs(
    register_pack: Optional[RegisterPack],
    *,
    warmth_level: Optional[str] = None,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    return pack_highlight_kwargs(
        register_pack, warmth_level=warmth_level, language=language
    )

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
        radio_sig = (
            st.session_state.get("current_run_id"),
            tuple(c.get("draft", "") for c in valid_angles),
        )
        if (
            st.session_state.get("_angle_radio_sync_sig") != radio_sig
            or st.session_state.get("angle_switcher_radio") not in angle_labels
        ):
            st.session_state["_angle_radio_sync_sig"] = radio_sig
            st.session_state["angle_switcher_radio"] = angle_labels[safe_idx]
        picked_label = st.radio(
            "Explore generated angles",
            options=angle_labels,
            horizontal=True,
            key="angle_switcher_radio",
        )
        picked_idx = (
            angle_labels.index(picked_label) if picked_label is not None else safe_idx
        )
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
        edit_sig = (
            st.session_state.get("current_run_id"),
            platform.id,
            tuple(best_content) if isinstance(best_content, list) else str(best_content),
        )
        sig_changed = st.session_state.get("_inline_edit_sync_sig") != edit_sig
        if sig_changed:
            st.session_state["_inline_edit_sync_sig"] = edit_sig

        if platform.kind == "multi" and isinstance(best_content, list):
            st.caption(
                "Edit any part below. Saved changes immediately become the source of truth for Cascade."
            )
            edited_parts: List[str] = []
            for idx, part in enumerate(best_content):
                part_key = f"inline_edit_part_{platform.id}_{idx}"
                if sig_changed or part_key not in st.session_state:
                    st.session_state[part_key] = part
                val = st.text_area(
                    f"{platform.item_label} {idx + 1}/{len(best_content)}",
                    height=110,
                    key=part_key,
                )
                edited_parts.append(val.strip())
            if st.button("Save changes", type="primary", key="save_inline_multi_btn"):
                cleaned = [p for p in edited_parts if p]
                if cleaned:
                    saved_edit = cleaned
                else:
                    st.warning("Content is empty — nothing was saved.")
        else:
            st.caption(
                "Edit directly below. Saved changes immediately become the source of truth for Cascade and Diff."
            )
            single_key = f"inline_edit_single_{platform.id}"
            if sig_changed or single_key not in st.session_state:
                st.session_state[single_key] = str(best_content)
            edited_str = st.text_area(
                f"Edit {platform.item_label}",
                height=240,
                key=single_key,
            )
            if st.button("Save changes", type="primary", key="save_inline_single_btn"):
                if edited_str.strip():
                    saved_edit = edited_str.strip()
                else:
                    st.warning("Content is empty — nothing was saved.")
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
        seen_slop_lower: set[str] = set()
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
                low = s.lower()
                if low not in seen_slop_lower:
                    seen_slop_lower.add(low)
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
