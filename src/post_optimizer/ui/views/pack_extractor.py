"""Personal Dialect Pack extractor panel view."""


import html
from typing import Optional

import streamlit as st

from post_optimizer.constants import (
    INGEST_MAX_BYTES,
)
from post_optimizer.core.pack_extractor import (
    MIN_PERSONAL_PACK_SAMPLES,
    parse_sample_posts,
)
from post_optimizer.models import (
    Workspace,
)
from post_optimizer.services.packs import (
    delete_custom_pack as delete_custom_register_pack,
)
from post_optimizer.services.packs import (
    extract_personal_pack_service,
)
from post_optimizer.services.packs import (
    list_custom_pack_ids as list_custom_register_pack_ids,
)
from post_optimizer.services.packs import (
    list_packs as list_register_packs,
)
from post_optimizer.ui.cache import (
    get_cached_dspy_lm,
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
                except Exception as exc:
                    st.warning(f"Could not read uploaded file: {exc}")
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
                if use_ai_enrich:
                    lm_instance = get_cached_dspy_lm(
                        gen_model, use_cache=st.session_state.use_cache
                    )
                result = extract_personal_pack_service(
                    pack_name=pack_name.strip(),
                    samples=parsed_preview,
                    default_platform_id=active_platform_id,
                    use_ai=use_ai_enrich,
                    adapter_key=adapter_key,
                    lm=lm_instance,
                    workspace_id=workspace.id,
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
