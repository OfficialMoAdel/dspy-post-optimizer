"""Personal Dialect Pack tab section controller."""

import streamlit as st

from post_optimizer.platforms import ARABIC_DIALECT_PRESETS
from post_optimizer.services.packs import get_pack as get_register_pack
from post_optimizer.services.workspaces import upsert_workspace
from post_optimizer.ui.runtime_config import StudioRuntimeConfig, UiRuntimeDeps
from post_optimizer.ui.views.pack_extractor import render_personal_pack_extractor_panel


def render_packs_section(cfg: StudioRuntimeConfig, deps: UiRuntimeDeps) -> None:
    """Render Personal Dialect Pack extractor and handle auto-binding to workspace."""
    newly_bound_pack_id = render_personal_pack_extractor_panel(
        workspace=cfg.active_workspace,
        gen_model=cfg.gen_model,
        adapter_key=cfg.adapter_key,
        active_platform_id=cfg.active_platform.id,
    )
    if newly_bound_pack_id:
        st.session_state.register_pack_id = newly_bound_pack_id
        st.session_state["_pending_register_pack_id"] = newly_bound_pack_id
        bound_pack_obj = get_register_pack(newly_bound_pack_id)
        next_dialect = (
            bound_pack_obj.dialect
            if bound_pack_obj and bound_pack_obj.dialect in ARABIC_DIALECT_PRESETS
            else cfg.arabic_dialect
        )
        st.session_state.arabic_dialect = next_dialect
        upsert_workspace(
            cfg.active_workspace.model_copy(
                update={
                    "default_register_pack": newly_bound_pack_id,
                    "default_dialect": next_dialect,
                }
            )
        )
        deps.persist_current_settings(
            register_pack_id=newly_bound_pack_id,
            arabic_dialect=next_dialect,
        )
        st.rerun()
