"""Zero-Friction Content Ingest controller inside Content Studio."""

import streamlit as st

from post_optimizer.ui.runtime_config import StudioRuntimeConfig
from post_optimizer.ui.session_state_manager import SessionStateManager
from post_optimizer.ui.views.ingest import render_ingest_panel


def render_ingest_section(cfg: StudioRuntimeConfig) -> None:
    """Render Content Ingest panel and queue studio/campaign brief transfers."""
    ingest_for_studio, ingest_for_campaign = render_ingest_panel(
        workspace=cfg.active_workspace,
        gen_model=cfg.gen_model,
        adapter_key=cfg.adapter_key,
        pricing_map=cfg.pricing_map,
    )
    if ingest_for_studio:
        SessionStateManager.composer().queue_input_transfer(ingest_for_studio)
        st.session_state.steer_notice = "Loaded imported brief into the Studio composer."
        st.rerun()
    if ingest_for_campaign:
        SessionStateManager.composer().queue_campaign_brief_transfer(ingest_for_campaign)
        st.session_state.steer_notice = (
            "Sent imported brief to the Weekly Campaign tab."
        )
        st.rerun()
