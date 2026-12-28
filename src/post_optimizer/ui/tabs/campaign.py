"""Weekly Campaign tab controller."""

from typing import List, Optional

import streamlit as st

from post_optimizer.models import RegisterPack
from post_optimizer.platforms import get_platform_profile
from post_optimizer.services.generation import CampaignRequest, generate_campaign
from post_optimizer.shared.text import parse_style_examples_text
from post_optimizer.ui.runtime_config import StudioRuntimeConfig, UiRuntimeDeps
from post_optimizer.ui.session_state_manager import SessionStateManager
from post_optimizer.ui.views.campaign import render_campaign_generator_tab


def render_campaign_tab(
    cfg: StudioRuntimeConfig,
    deps: UiRuntimeDeps,
    *,
    banned_phrases: List[str],
    active_register_pack: Optional[RegisterPack],
) -> None:
    """Render and handle the Weekly Campaign tab."""
    campaign_trigger, campaign_load = render_campaign_generator_tab(
        active_platforms=cfg.active_platforms,
        default_platform_id=cfg.active_platform.id,
        campaign_plan=st.session_state.get("campaign_plan"),
        banned_phrases=banned_phrases,
        register_pack=active_register_pack,
        warmth_level=cfg.warmth_level,
        language=cfg.output_language,
    )
    if campaign_trigger is not None:
        brief_txt, camp_pid, chosen_angles = campaign_trigger
        camp_prof = get_platform_profile(camp_pid)
        with st.spinner(
            f"Generating {len(chosen_angles)}-angle weekly campaign for {camp_prof.short_label}..."
        ):
            try:
                gen_lm = deps.get_dspy_lm(
                    cfg.gen_model, use_cache=st.session_state.use_cache
                )
                camp_resp = generate_campaign(
                    CampaignRequest(
                        source_brief=brief_txt,
                        platform_id=camp_pid,
                        workspace_id=cfg.active_workspace.id,
                        angle_ids=chosen_angles,
                        persona_id=cfg.active_persona.id,
                        language=cfg.output_language,
                        arabic_dialect=cfg.arabic_dialect,
                        register_pack_id=cfg.register_pack_id or "off",
                        warmth_level=cfg.warmth_level or "off",
                        voice_strategy=cfg.voice_strategy,
                        target_parts=st.session_state.thread_length,
                        adapter_key=cfg.adapter_key,
                        extra_style_examples=parse_style_examples_text(
                            st.session_state.style_examples_text
                        ),
                        history_records=st.session_state.optimization_history,
                        use_compiled_voice_override=cfg.active_compiled_voice,
                        pricing_map=cfg.pricing_map,
                        generator_lm=gen_lm,
                    )
                )
                st.session_state.campaign_plan = camp_resp.plan
                st.rerun()
            except Exception as exc:
                st.error(f"Weekly campaign generation failed: {exc}")

    if campaign_load is not None:
        target_pid, drafted_content = campaign_load
        resolved_pid = SessionStateManager.workspace().select_platform(target_pid)
        deps.persist_current_settings(platform_id=resolved_pid)
        SessionStateManager.reset_optimization_state()
        st.session_state.best_content = drafted_content
        st.session_state.candidate_content = drafted_content
        st.session_state.optimizing_text = (
            st.session_state.campaign_plan.source_brief
            if st.session_state.get("campaign_plan")
            else ""
        )
        SessionStateManager.composer().queue_input_transfer(
            st.session_state.optimizing_text
        )
        st.session_state.steer_notice = (
            "Loaded campaign angle into Content Studio Preview. You can now edit, steer, or Cascade it."
        )
        st.rerun()
