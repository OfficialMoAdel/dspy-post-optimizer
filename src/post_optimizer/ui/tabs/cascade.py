"""Parallel Cross-Platform Cascade tab controller inside Content Studio."""

import streamlit as st

from post_optimizer.services.generation import CascadeRequest, cascade_repurpose
from post_optimizer.services.runs import (
    save_cascade_outputs as save_cascade_outputs_for_run,
)
from post_optimizer.shared.text import parse_style_examples_text
from post_optimizer.ui.runtime_config import StudioRuntimeConfig, UiRuntimeDeps
from post_optimizer.ui.session_state_manager import SessionStateManager
from post_optimizer.ui.views.cascade import render_cascade_section


def render_cascade_tab(
    cfg: StudioRuntimeConfig,
    deps: UiRuntimeDeps,
    *,
    input_text: str,
) -> None:
    """Render Cascade section and execute parallel repurposing or Deep Optimize handoff."""
    cascade_trigger, deep_opt_trigger = render_cascade_section(
        anchor_platform=cfg.active_platform,
        best_content=st.session_state.best_content,
        active_platforms=cfg.active_platforms,
        cascade_drafts=st.session_state.cascade_drafts,
        cascade_usage=st.session_state.cascade_usage,
    )

    if cascade_trigger is not None:
        target_ids, cascade_lang = cascade_trigger
        with st.spinner(
            f"Generating parallel drafts for {len(target_ids)} platform(s)..."
        ):
            try:
                gen_lm = deps.get_dspy_lm(
                    cfg.gen_model, use_cache=st.session_state.use_cache
                )
                casc_resp = cascade_repurpose(
                    CascadeRequest(
                        anchor_content=st.session_state.best_content,
                        source_platform_id=cfg.active_platform.id,
                        target_platform_ids=target_ids,
                        original_concept=st.session_state.optimizing_text
                        or input_text.strip(),
                        workspace_id=cfg.active_workspace.id,
                        persona_id=cfg.active_persona.id,
                        language=cascade_lang,
                        arabic_dialect=cfg.arabic_dialect,
                        register_pack_id=cfg.register_pack_id or "off",
                        warmth_level=cfg.warmth_level or "off",
                        voice_strategy=cfg.voice_strategy,
                        target_parts=st.session_state.thread_length,
                        adapter_key=cfg.adapter_key,
                        extra_style_examples=parse_style_examples_text(
                            st.session_state.style_examples_text
                        ),
                        pricing_map=cfg.pricing_map,
                        generator_lm=gen_lm,
                    )
                )
                st.session_state.cascade_drafts = casc_resp.drafts
                st.session_state.cascade_usage = casc_resp.usage
                if st.session_state.get("current_run_id"):
                    save_cascade_outputs_for_run(
                        int(st.session_state.current_run_id),
                        casc_resp.drafts,
                    )
                st.rerun()
            except Exception as e:
                st.error(f"Cascade repurposing failed: {str(e)}")

    if deep_opt_trigger is not None:
        target_pid, drafted_content = deep_opt_trigger
        seed_text = (
            "\n\n".join(drafted_content)
            if isinstance(drafted_content, list)
            else str(drafted_content)
        )
        st.session_state.platform_id = target_pid
        st.session_state._pending_input = seed_text
        deps.persist_current_settings(platform_id=target_pid)
        SessionStateManager.reset_optimization_state()
        SessionStateManager.update(
            optimizing_text=seed_text.strip(),
            optimization_running=True,
        )
        st.rerun()
