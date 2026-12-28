"""Auto-Voice nudge banner, run outcome feedback bar, and saved optimization history view."""


from typing import Callable, List, Optional, Union

import streamlit as st

from post_optimizer.constants import (
    DEFAULT_WORKSPACE_ID,
    OUTCOME_TAG_HIGH,
    OUTCOME_TAG_WEAK,
)
from post_optimizer.models import (
    OptimizationRecord,
    PlatformProfile,
    VoiceNudgeStatus,
)
from post_optimizer.platforms import get_platform_profile
from post_optimizer.services.runs import (
    list_runs as load_optimization_history,
)
from post_optimizer.services.runs import (
    update_run_feedback,
)
from post_optimizer.shared.text import (
    format_thread_for_export,
)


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
    *,
    export_json_factory: Optional[Callable[[], str]] = None,
) -> None:
    """Filterable, searchable, paginated history browser with real-world outcome tags & published edits."""
    export_data: Optional[Union[str, Callable[[], str]]] = (
        export_json_str if export_json_str is not None else export_json_factory
    )
    if not records and export_data is None:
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
            if export_data is not None:
                st.write("")
                st.write("")
                st.download_button(
                    "Export JSON",
                    data=export_data,
                    file_name="post_optimizer_backup.json",
                    mime="application/json",
                    key="export_db_json_history_btn",
                    width="stretch",
                )

        filtered: List[OptimizationRecord] = []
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
        if total_pages > 1:
            raw_page = int(st.session_state.get("history_page_num", 1) or 1)
            clamped_page = max(1, min(total_pages, raw_page))
            st.session_state["history_page_num"] = clamped_page
            page = st.number_input(
                "Page",
                min_value=1,
                max_value=total_pages,
                step=1,
                key="history_page_num",
            )
        else:
            st.session_state["history_page_num"] = 1
            page = 1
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
                    edit_key = f"hist_human_edit_{rec_key}"
                    sync_key = f"_hist_human_edit_src_{rec_key}"
                    if (
                        st.session_state.get(sync_key) != default_published
                        or edit_key not in st.session_state
                    ):
                        st.session_state[sync_key] = default_published
                        st.session_state[edit_key] = default_published
                    published_val = st.text_area(
                        "Published / manually edited version (trains your real voice)",
                        height=110,
                        key=edit_key,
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
