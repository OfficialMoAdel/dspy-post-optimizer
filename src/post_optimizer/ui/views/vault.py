"""Brand & Fact Vault + Preferred Glossary management tab view."""


import html
from typing import List, Optional

import streamlit as st

from post_optimizer.constants import (
    FACT_VAULT_CATEGORIES,
    GLOSSARY_KINDS,
)
from post_optimizer.core.glossary import (
    merge_glossary_entries,
    normalize_phrase_key,
)
from post_optimizer.models import (
    FactVaultEntry,
    GlossaryEntry,
    RegisterPack,
    Workspace,
)
from post_optimizer.services.workspaces import (
    delete_fact,
    delete_glossary_entry,
    list_facts,
    list_glossary,
    upsert_fact,
    upsert_glossary_entry,
)
from post_optimizer.shared.text import (
    is_rtl_text,
    parse_banned_phrases_text,
)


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

    # Apply pre-widget form resets queued after a successful save (safe in Streamlit)
    if st.session_state.pop(f"_clear_fv_form_{workspace.id}", False):
        st.session_state[f"fv_content_{workspace.id}"] = ""
        st.session_state[f"fv_banned_{workspace.id}"] = ""
    if st.session_state.pop(f"_clear_gl_form_{workspace.id}", False):
        st.session_state[f"gl_source_{workspace.id}"] = ""
        st.session_state[f"gl_target_{workspace.id}"] = ""
        st.session_state[f"gl_variants_{workspace.id}"] = ""
        st.session_state.pop(f"_editing_gl_id_{workspace.id}", None)
    prefill_gl = st.session_state.pop(f"_prefill_gl_form_{workspace.id}", None)
    if isinstance(prefill_gl, dict):
        st.session_state[f"gl_source_{workspace.id}"] = prefill_gl["source"]
        st.session_state[f"gl_target_{workspace.id}"] = prefill_gl["target"]
        st.session_state[f"gl_variants_{workspace.id}"] = prefill_gl["variants"]
        st.session_state[f"gl_kind_{workspace.id}"] = prefill_gl["kind"]
        st.session_state[f"gl_priority_{workspace.id}"] = prefill_gl["priority"]
        st.session_state[f"_editing_gl_id_{workspace.id}"] = prefill_gl["id"]

    all_banned: List[str] = []
    seen_banned: set[str] = set()
    for entry in facts:
        for bp in entry.banned_phrases:
            low = bp.lower()
            if low not in seen_banned:
                seen_banned.add(low)
                all_banned.append(bp)

    st.caption(
        f"Active grounding: **{len(facts)}** fact entry(s) · **{len(all_banned)}** banned phrase(s) enforced."
    )

    col_form, col_list = st.columns([1.2, 1.8])

    with col_form:
        st.markdown("#### Add brand fact or banned phrases")
        category = (
            st.selectbox(
                "Category",
                options=FACT_VAULT_CATEGORIES,
                key=f"fv_category_{workspace.id}",
            )
            or FACT_VAULT_CATEGORIES[0]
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
            clean_content = content.strip()
            if clean_content or parsed_banned:
                norm_banned = tuple(sorted(b.lower() for b in parsed_banned))
                is_dup = any(
                    f.category == category
                    and f.content.strip().lower() == clean_content.lower()
                    and tuple(sorted(b.lower() for b in f.banned_phrases)) == norm_banned
                    for f in facts
                )
                if is_dup:
                    st.info("An identical Fact Vault entry already exists.")
                else:
                    upsert_fact(
                        FactVaultEntry(
                            workspace_id=workspace.id,
                            category=category,
                            content=clean_content,
                            banned_phrases=parsed_banned,
                        )
                    )
                    st.session_state.fact_vault_entries = list_facts(workspace.id)
                    st.session_state[f"_clear_fv_form_{workspace.id}"] = True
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
            clean_src = g_source.strip()
            clean_tgt = g_target.strip()
            if clean_src and clean_tgt:
                editing_id = st.session_state.get(f"_editing_gl_id_{workspace.id}")
                norm_src = normalize_phrase_key(clean_src)
                norm_match = next(
                    (
                        item
                        for item in ws_glossary
                        if normalize_phrase_key(item.source) == norm_src
                    ),
                    None,
                )
                editing_match = (
                    next((item for item in ws_glossary if item.id == editing_id), None)
                    if editing_id is not None
                    else None
                )
                existing_gl = norm_match or editing_match
                parsed_variants = parse_banned_phrases_text(g_variants_raw)
                if (
                    existing_gl is not None
                    and editing_id != existing_gl.id
                    and not g_variants_raw.strip()
                ):
                    parsed_variants = list(existing_gl.variants)
                upsert_glossary_entry(
                    GlossaryEntry(
                        id=existing_gl.id if existing_gl is not None else None,
                        workspace_id=workspace.id,
                        source=clean_src,
                        target=clean_tgt,
                        variants=parsed_variants,
                        kind=g_kind,  # type: ignore[arg-type]
                        priority=g_priority,
                    )
                )
                st.session_state.glossary_entries = list_glossary(workspace.id)
                st.session_state[f"_clear_gl_form_{workspace.id}"] = True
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
                    c_info, c_edit, c_del = st.columns([4.0, 0.7, 0.7])
                    with c_info:
                        safe_source = item.source.replace("`", "'")
                        st.markdown(
                            f"**[{item.priority}]** `{safe_source}` → "
                            f"**{html.escape(item.target)}** *({item.kind})*"
                        )
                        if item.variants:
                            st.caption("Variants: " + ", ".join(item.variants))
                    with c_edit:
                        if item.id is not None and st.button(
                            "✏️",
                            key=f"gl_edit_{workspace.id}_{item.id}",
                            help="Edit glossary term",
                        ):
                            st.session_state[f"_prefill_gl_form_{workspace.id}"] = {
                                "id": item.id,
                                "source": item.source,
                                "target": item.target,
                                "variants": ", ".join(item.variants),
                                "kind": item.kind,
                                "priority": item.priority,
                            }
                            st.rerun()
                    with c_del:
                        if item.id is not None and st.button(
                            "✕",
                            key=f"gl_del_{workspace.id}_{item.id}",
                            help="Delete glossary term",
                        ):
                            if st.session_state.get(f"_editing_gl_id_{workspace.id}") == item.id:
                                st.session_state.pop(f"_editing_gl_id_{workspace.id}", None)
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
                    st.text(
                        f"[{item.priority}] {item.source} → {item.target} ({item.kind})"
                    )
                if len(register_pack.glossary) > 15:
                    st.caption(
                        f"Showing first 15 of {len(register_pack.glossary)} pack defaults."
                    )
