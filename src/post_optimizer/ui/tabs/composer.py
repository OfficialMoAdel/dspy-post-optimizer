"""Content Studio main composer, preview, steering, optimization, and history tab controller."""

from typing import List, Optional

import streamlit as st

from post_optimizer.constants import (
    GEPA_DEFAULT_BUDGET,
    HISTORY_RECENT_COUNT,
    HISTORY_RECENT_INDICATOR,
    HISTORY_TRUNCATE_LENGTH,
    INPUT_HEIGHT,
)
from post_optimizer.core.prompt_formatting import build_platform_context_note
from post_optimizer.lm_factory import get_dspy_adapter
from post_optimizer.models import (
    GlossaryEntry,
    RegisterPack,
    TokenUsage,
    VoiceProfileRecord,
)
from post_optimizer.services.generation import build_optimizer
from post_optimizer.services.routing import recommend_content_route
from post_optimizer.services.runs import (
    export_all_json as export_database_json,
)
from post_optimizer.services.runs import (
    list_runs as load_optimization_history,
)
from post_optimizer.services.runs import (
    prepend_input_history as add_to_input_history,
)
from post_optimizer.services.runs import (
    save_input_history,
    update_run_feedback,
)
from post_optimizer.services.steering import apply_surgical_steering
from post_optimizer.services.voice import (
    build_gepa_dataset,
    compile_and_register_voice_profile,
    compute_voice_nudge_status,
    is_gepa_available,
    list_voice_profile_records,
    prepare_style_and_voice,
    upsert_voice_profile_record,
)
from post_optimizer.shared.text import parse_style_examples_text
from post_optimizer.ui.optimization_manager import OptimizationManager
from post_optimizer.ui.runtime_config import StudioRuntimeConfig, UiRuntimeDeps
from post_optimizer.ui.session_state_manager import SessionStateManager
from post_optimizer.ui.tabs.cascade import render_cascade_tab
from post_optimizer.ui.tabs.ingest import render_ingest_section
from post_optimizer.ui.views.history import (
    render_run_outcome_bar,
    render_saved_results_history,
    render_voice_nudge_banner,
)
from post_optimizer.ui.views.inspector import (
    render_diff_and_score_tab,
    render_inspector_panels,
    render_judge_critique_tab,
    render_telemetry_strip,
)
from post_optimizer.ui.views.preview import render_preview_workspace
from post_optimizer.ui.views.styles import render_route_recommendation


def render_composer_tab(
    cfg: StudioRuntimeConfig,
    deps: UiRuntimeDeps,
    *,
    fact_vault_text: str,
    banned_phrases: List[str],
    workspace_glossary: List[GlossaryEntry],
    active_register_pack: Optional[RegisterPack],
) -> None:
    """Render and coordinate the Content Studio composer, preview, steering, and optimization loop."""
    active_workspace = cfg.active_workspace
    pricing_map = cfg.pricing_map
    active_platform = cfg.active_platform
    active_platforms = cfg.active_platforms
    active_persona = cfg.active_persona
    output_language = cfg.output_language
    arabic_dialect = cfg.arabic_dialect
    warmth_level = cfg.warmth_level
    is_lab = cfg.studio_mode == "lab"
    optimization_strategy = cfg.optimization_strategy
    voice_strategy = cfg.voice_strategy
    gen_model = cfg.gen_model
    eval_model = cfg.eval_model
    adapter_key = cfg.adapter_key
    use_parallel = cfg.use_parallel
    enable_streaming = cfg.enable_streaming
    active_compiled_voice = cfg.active_compiled_voice
    iterations = cfg.iterations
    patience = cfg.patience

    active_categories = st.session_state.platform_categories.get(
        active_platform.id, active_platform.default_categories
    )

    # Auto-Voice Nudge: quiet refresh prompt when 5+ new real winners accumulate
    ws_voice_profiles = list_voice_profile_records(
        workspace_id=active_workspace.id,
        platform_id=active_platform.id,
    )
    voice_nudge = compute_voice_nudge_status(
        workspace_id=active_workspace.id,
        platform_id=active_platform.id,
        history_records=st.session_state.optimization_history,
        voice_profiles=ws_voice_profiles,
    )
    nudge_action = render_voice_nudge_banner(voice_nudge, active_platform)
    if nudge_action == "dismiss":
        st.rerun()
    elif nudge_action == "refresh":
        gepa_ok, gepa_reason = is_gepa_available()
        if voice_strategy in ("gepa", "hybrid") and gepa_ok:
            with st.spinner(
                f"Refreshing GEPA voice profile for {active_platform.short_label}..."
            ):
                try:
                    ds = build_gepa_dataset(
                        platform_id=active_platform.id,
                        history_records=st.session_state.optimization_history,
                        custom_examples_text="",
                        categories=active_categories,
                        persona=active_persona,
                        language=output_language,
                        arabic_dialect=arabic_dialect,
                        fact_vault_text=fact_vault_text,
                    )
                    if len(ds) >= 2:
                        g_lm = deps.get_dspy_lm(
                            gen_model, use_cache=st.session_state.use_cache
                        )
                        e_lm = deps.get_evaluator_lm(
                            eval_model, use_cache=st.session_state.use_cache
                        )
                        r_lm = deps.get_dspy_lm(
                            gen_model, temperature=0.8, use_cache=False
                        )
                        _, refresh_usage = compile_and_register_voice_profile(
                            platform_id=active_platform.id,
                            trainset=ds,
                            categories=active_categories,
                            generator_lm=g_lm,
                            evaluator_lm=e_lm,
                            reflection_lm=r_lm,
                            adapter=get_dspy_adapter(adapter_key),
                            max_metric_calls=GEPA_DEFAULT_BUDGET,
                            workspace_id=active_workspace.id,
                            dialect=arabic_dialect,
                            banned_phrases=banned_phrases,
                            trained_on_count=voice_nudge.total_winners,
                        )
                        st.session_state.run_token_usage = (
                            st.session_state.run_token_usage + refresh_usage
                        )
                        st.session_state.last_error = ""
                        st.session_state.steer_notice = (
                            f"Refreshed GEPA voice profile from {voice_nudge.total_winners} winners."
                        )
                    else:
                        st.session_state.last_error = (
                            "Need at least 2 examples to compile a GEPA profile."
                        )
                except Exception as e:
                    st.session_state.last_error = (
                        f"Auto-voice refresh failed: {str(e)}"
                    )
        elif voice_strategy == "gepa" and not gepa_ok:
            st.session_state.last_error = (
                f"Cannot refresh GEPA voice profile: {gepa_reason}"
            )
        else:
            upsert_voice_profile_record(
                VoiceProfileRecord(
                    workspace_id=active_workspace.id,
                    platform_id=active_platform.id,
                    dialect=arabic_dialect,
                    strategy="dynamic_few_shot",
                    artifact_path="sqlite://dynamic_few_shot",
                    val_metrics={"source_winners": voice_nudge.total_winners},
                    trained_on_count=voice_nudge.total_winners,
                )
            )
            st.session_state.last_error = ""
            st.session_state.steer_notice = (
                f"Voice snapshot refreshed with {voice_nudge.total_winners} real winners "
                "(Dynamic Few-Shot active)."
            )
        st.rerun()

    # Apply pending input transfer (e.g. from Cascade 'Deep Optimize' or Ingest) BEFORE text_area renders
    if st.session_state.get("_pending_input") is not None:
        st.session_state.main_text_input = st.session_state._pending_input
        st.session_state._pending_input = None

    render_ingest_section(cfg)

    if (
        st.session_state.get("last_error")
        and not st.session_state.optimization_running
    ):
        st.error(st.session_state.last_error)

    if (
        st.session_state.get("steer_notice")
        and not st.session_state.optimization_running
    ):
        st.success(st.session_state.steer_notice)

    def on_history_select() -> None:
        if st.session_state.history_selector:
            st.session_state.main_text_input = st.session_state.history_selector
            st.session_state.history_selector = ""

    if st.session_state.input_history:

        def format_history_option(x: str) -> str:
            if x == "":
                return "Load a recent note..."
            idx = (
                st.session_state.input_history.index(x)
                if x in st.session_state.input_history
                else -1
            )
            prefix = (
                HISTORY_RECENT_INDICATOR if 0 <= idx < HISTORY_RECENT_COUNT else ""
            )
            truncated = (
                x[:HISTORY_TRUNCATE_LENGTH] + "..."
                if len(x) > HISTORY_TRUNCATE_LENGTH
                else x
            )
            return f"{prefix}{truncated}"

        st.selectbox(
            "Recent inputs",
            options=[""] + st.session_state.input_history,
            format_func=format_history_option,
            key="history_selector",
            on_change=on_history_select,
        )

    input_text = st.text_area(
        f"Idea, raw notes, or draft for {active_platform.name}",
        placeholder="Paste rough notes, a technical insight, a product offer, or a draft post (English or Arabic)...",
        height=INPUT_HEIGHT,
        key="main_text_input",
    )

    opt_row_l, opt_row_r = st.columns([2, 2])
    with opt_row_l:
        polish_draft = st.checkbox(
            "✨ Polish existing draft (keep as baseline contender)",
            key="polish_draft",
            help="Enable only when the input above is already a finished post you want refined rather than raw notes.",
        )
    with opt_row_r:
        with st.expander("Style examples (optional)", expanded=False):
            st.text_area(
                "Paste 2 to 3 of your best past posts separated by a line with ---",
                placeholder="Example post 1...\n\n---\n\nExample post 2...",
                height=110,
                key="style_examples_text",
            )

    can_start = (
        bool(input_text.strip())
        and len(active_categories) > 0
        and not st.session_state.optimization_running
    )

    if is_lab:
        btn_col1, btn_col2, btn_col3 = st.columns([2.4, 1.3, 1.3])
    else:
        btn_col1, btn_col2 = st.columns([3, 1.5])
        btn_col3 = None

    action_label = (
        f"▶ Generate {active_platform.short_label}"
        if optimization_strategy == "pairwise" and active_platform.kind == "single"
        else f"▶ Optimize {active_platform.short_label}"
    )
    with btn_col1:
        start_clicked = st.button(
            action_label,
            type="primary",
            width="stretch",
            disabled=not can_start,
        )
    with btn_col2:
        route_clicked = st.button(
            "🧭 Smart Route",
            width="stretch",
            disabled=not bool(input_text.strip())
            or st.session_state.optimization_running,
            help="Suggests the best Anchor platform and Cascade targets in 1 fast call.",
        )
    rerun_clicked = False
    if btn_col3 is not None:
        with btn_col3:
            rerun_clicked = st.button(
                "🔄 Fresh seed", width="stretch", disabled=not can_start
            )

    if route_clicked and input_text.strip():
        with st.spinner("Analyzing idea and recommending best platforms..."):
            try:
                router_lm = deps.get_evaluator_lm(
                    eval_model, use_cache=st.session_state.use_cache
                )
                route_usage: List[TokenUsage] = []
                rec = recommend_content_route(
                    input_text=input_text.strip(),
                    active_platform_ids=active_platforms,
                    persona=active_persona,
                    router_lm=router_lm,
                    adapter=get_dspy_adapter(adapter_key),
                    pricing_map=pricing_map,
                    usage_out=route_usage,
                )
                if route_usage:
                    st.session_state.run_token_usage = (
                        st.session_state.run_token_usage + route_usage[0]
                    )
                st.session_state.route_recommendation = rec
                st.rerun()
            except Exception as e:
                st.error(f"Smart Route failed: {str(e)}")

    switched_anchor = render_route_recommendation(
        st.session_state.route_recommendation
    )
    if switched_anchor and switched_anchor in active_platforms:
        resolved_anchor = SessionStateManager.workspace().select_platform(
            switched_anchor, active_platforms=active_platforms
        )
        if st.session_state.route_recommendation:
            st.session_state.thread_length = (
                st.session_state.route_recommendation.suggested_parts
            )
        deps.persist_current_settings(platform_id=resolved_anchor)
        SessionStateManager.reset_optimization_state()
        st.rerun()

    if (
        st.session_state.completion_message
        and not st.session_state.optimization_running
    ):
        st.success(st.session_state.completion_message)

    if is_lab and (
        st.session_state.iteration_count > 0
        or st.session_state.run_token_usage.total_tokens > 0
    ):
        render_telemetry_strip(
            iteration_count=st.session_state.iteration_count,
            best_score=st.session_state.best_score,
            no_improvement_count=st.session_state.no_improvement_count,
            patience=patience,
            last_temp=st.session_state.last_temperature,
            token_usage=st.session_state.run_token_usage,
        )

    def _request_stop() -> None:
        st.session_state.stop_requested = True
        st.session_state.optimization_running = False
        if not st.session_state.get("completion_message"):
            st.session_state.completion_message = (
                f"⏹ **{active_platform.short_label} Optimization stopped by user.**"
            )

    if st.session_state.optimization_running:
        st.button(
            "⏹ Stop optimization",
            key="stop_optimization_btn",
            on_click=_request_stop,
        )

    progress_placeholder = st.empty()
    status_placeholder = st.empty()
    live_preview_placeholder = st.empty()

    if not st.session_state.optimization_running:
        has_output = (
            bool(st.session_state.best_content)
            if isinstance(st.session_state.best_content, list)
            else bool(str(st.session_state.best_content or "").strip())
        )
        if (
            has_output
            or st.session_state.scores_history
            or st.session_state.cascade_drafts
        ):
            t_prev, t_crit, t_diff, t_casc = st.tabs(
                ["👁️ Preview", "📊 Judge Critique", "🔍 Diff & Score", "⚡ Cascade"]
            )

            with t_prev:
                edited_content, switched_angle_idx, steer_preset_id = (
                    render_preview_workspace(
                        best_content=st.session_state.best_content,
                        platform=active_platform,
                        add_numbering=st.session_state.add_numbering,
                        target_tweet_index=st.session_state.target_tweet_index,
                        parallel_candidates=st.session_state.parallel_candidates,
                        selected_angle_index=st.session_state.selected_angle_index,
                        steer_disabled=st.session_state.optimization_running,
                        banned_phrases=banned_phrases,
                        register_pack=active_register_pack,
                        warmth_level=warmth_level,
                        language=output_language,
                    )
                )

                if edited_content is not None:
                    st.session_state.best_content = edited_content
                    st.session_state.editing_anchor = False
                    if st.session_state.get("current_run_id"):
                        update_run_feedback(
                            run_id=int(st.session_state.current_run_id),
                            human_final_output=edited_content,
                        )
                        st.session_state.optimization_history = (
                            load_optimization_history(
                                workspace_id=active_workspace.id
                            )
                        )
                    st.session_state.steer_notice = (
                        "Saved manual edits to SQLite. Cascade, Diff, and Voice Learning now use your edited version."
                    )
                    st.rerun()

                render_run_outcome_bar(
                    run_id=st.session_state.get("current_run_id"),
                    records=st.session_state.optimization_history,
                    workspace_id=active_workspace.id,
                )

                if switched_angle_idx is not None:
                    valid_angles = [
                        c
                        for c in (st.session_state.parallel_candidates or [])
                        if c.get("draft") and c.get("valid", "yes") == "yes"
                    ]
                    if 0 <= switched_angle_idx < len(valid_angles):
                        st.session_state.selected_angle_index = switched_angle_idx
                        st.session_state.best_content = valid_angles[
                            switched_angle_idx
                        ]["draft"]
                        st.session_state.steer_notice = (
                            f"Switched preview to Angle #{switched_angle_idx + 1}: "
                            f"{valid_angles[switched_angle_idx].get('angle', '')}"
                        )
                        st.rerun()

                if steer_preset_id is not None and isinstance(
                    st.session_state.best_content, str
                ):
                    with st.spinner("Applying steering preset..."):
                        try:
                            steer_lm = deps.get_dspy_lm(
                                gen_model, use_cache=st.session_state.use_cache
                            )
                            outcome = apply_surgical_steering(
                                preset_id=steer_preset_id,
                                original_concept=st.session_state.optimizing_text
                                or input_text.strip(),
                                current_post=st.session_state.best_content,
                                platform=active_platform,
                                persona=active_persona,
                                workspace=active_workspace,
                                output_language=output_language,
                                arabic_dialect=arabic_dialect,
                                fact_vault_text=fact_vault_text,
                                banned_phrases=banned_phrases,
                                steer_lm=steer_lm,
                                adapter=get_dspy_adapter(adapter_key),
                                voice_strategy=voice_strategy,
                                use_compiled_voice=active_compiled_voice,
                                manual_style_examples=parse_style_examples_text(
                                    st.session_state.style_examples_text
                                ),
                                history_records=st.session_state.optimization_history,
                                register_pack=active_register_pack,
                                workspace_glossary=workspace_glossary,
                                warmth_level=warmth_level,
                                pricing_map=pricing_map,
                            )
                            st.session_state.best_content = outcome.result.content
                            st.session_state.run_token_usage = (
                                st.session_state.run_token_usage + outcome.usage
                            )
                            st.session_state.last_error = ""
                            lock_note = (
                                " (first line locked verbatim)"
                                if outcome.locked_prefix
                                else ""
                            )
                            st.session_state.steer_notice = (
                                f"Applied {outcome.preset_label}{lock_note} | "
                                f"Usage: {outcome.usage.formatted_summary()}"
                            )
                            st.rerun()
                        except Exception as e:
                            st.session_state.last_error = (
                                f"Steering ({steer_preset_id}) failed: {str(e)}"
                            )
                            st.rerun()

            with t_crit:
                latest_eval = (
                    st.session_state.scores_history[-1]
                    if st.session_state.scores_history
                    else None
                )
                render_judge_critique_tab(
                    latest_evaluation=latest_eval,
                    matchups=st.session_state.pairwise_matchups,
                    item_label=active_platform.item_label,
                    best_content=st.session_state.best_content,
                    candidate_content=st.session_state.candidate_content,
                    platform=active_platform,
                    target_tweet_index=st.session_state.target_tweet_index,
                )
                if is_lab:
                    render_inspector_panels(
                        st.session_state.generator_inputs,
                        st.session_state.evaluator_inputs,
                    )

            with t_diff:
                render_diff_and_score_tab(
                    original_text=st.session_state.optimizing_text,
                    best_content=st.session_state.best_content,
                    scores_history=st.session_state.scores_history,
                )

            with t_casc:
                render_cascade_tab(cfg, deps, input_text=input_text)

    if start_clicked or rerun_clicked:
        if rerun_clicked:
            st.session_state.run_seed += 1

        st.session_state.input_history = add_to_input_history(
            st.session_state.input_history, input_text
        )
        save_input_history(
            st.session_state.input_history,
            workspace_id=active_workspace.id,
        )

        SessionStateManager.composer().start_run_for_text(input_text)
        st.rerun()

    if st.session_state.optimization_running and st.session_state.optimizing_text:
        generator_lm = deps.get_dspy_lm(
            gen_model, use_cache=st.session_state.use_cache
        )
        evaluator_lm = deps.get_evaluator_lm(
            eval_model, use_cache=st.session_state.use_cache
        )
        adapter = get_dspy_adapter(adapter_key)
        style_examples, use_gepa_now = prepare_style_and_voice(
            workspace=active_workspace,
            platform_id=active_platform.id,
            query_text=st.session_state.optimizing_text,
            voice_strategy=voice_strategy,
            use_compiled_voice=active_compiled_voice,
            extra_style_examples=parse_style_examples_text(
                st.session_state.style_examples_text
            ),
            register_pack=active_register_pack,
            history_records=st.session_state.optimization_history,
        )
        platform_ctx = build_platform_context_note(
            active_platform,
            active_persona,
            language=output_language,
            arabic_dialect=arabic_dialect,
            fact_vault_text=fact_vault_text,
            register_pack=active_register_pack,
            input_text=st.session_state.optimizing_text,
            workspace_glossary=workspace_glossary,
            warmth_level=warmth_level,
        )
        optimizer, compiled_loaded = build_optimizer(
            platform_id=active_platform.id,
            workspace_id=active_workspace.id,
            strategy=optimization_strategy,
            categories=active_categories,
            generator_lm=generator_lm,
            evaluator_lm=evaluator_lm,
            platform_context=platform_ctx,
            adapter=adapter,
            style_examples=style_examples,
            use_gepa=use_gepa_now,
            target_parts=st.session_state.thread_length,
            iterations=iterations,
            patience=patience,
            run_seed=st.session_state.run_seed,
            reserve_numbering=st.session_state.add_numbering,
            enable_streaming=enable_streaming,
            use_parallel=use_parallel,
            polish_draft=polish_draft,
            banned_phrases=banned_phrases,
            pricing_map=pricing_map,
            register_pack=active_register_pack,
            warmth_level=warmth_level,
            language=output_language,
        )

        manager = OptimizationManager(optimizer)
        try:
            manager.run_optimization(
                input_text=st.session_state.optimizing_text,
                platform=active_platform,
                iterations=iterations,
                patience=patience,
                progress_placeholder=progress_placeholder,
                status_placeholder=status_placeholder,
                live_preview_placeholder=live_preview_placeholder,
                used_compiled_voice=compiled_loaded,
            )
        except Exception as e:
            st.session_state.completion_message = ""
            st.session_state.last_error = f"Optimization failed: {str(e)}"
        finally:
            st.session_state.optimization_running = False
            st.session_state.stop_requested = False
            st.rerun()

    render_saved_results_history(
        st.session_state.optimization_history,
        export_json_factory=export_database_json,
        workspace_id=active_workspace.id,
    )
