"""Zero-friction Content Ingest panel view."""


import html
import logging
from typing import Dict, Optional, Tuple

import streamlit as st

from post_optimizer.core.ingest import IngestError
from post_optimizer.models import (
    FactVaultEntry,
    IngestResult,
    ModelPricing,
    Workspace,
)
from post_optimizer.services.ingest_service import ingest_source
from post_optimizer.services.workspaces import (
    list_facts,
    upsert_fact,
)
from post_optimizer.ui.cache import (
    get_cached_dspy_lm,
)

logger = logging.getLogger(__name__)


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
                    lm = (
                        get_cached_dspy_lm(
                            gen_model, use_cache=st.session_state.use_cache
                        )
                        if use_llm_facts
                        else None
                    )
                    res, _, _ = ingest_source(
                        url=url_val.strip() if uploaded is None else None,
                        uploaded_filename=uploaded.name if uploaded is not None else None,
                        uploaded_bytes=uploaded.getvalue() if uploaded is not None else None,
                        workspace_id=workspace.id,
                        enrich_with_ai=use_llm_facts,
                        adapter_key=adapter_key,
                        lm=lm,
                        pricing_map=pricing_map,
                    )

                    st.session_state.last_ingest_result = res
                    st.rerun()
                except IngestError as exc:
                    st.error(f"Import failed: {exc}")
                except Exception:
                    logger.exception("Unexpected error during content ingest")
                    st.error(
                        "Import failed due to an unexpected error. Check the logs for details."
                    )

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
