"""
Workspace, Fact Vault, Preferred Glossary, Platform Rubrics, and Settings service
(zero Streamlit, zero direct SQLite).
"""

import logging
from typing import Any, Dict, List, Optional, Sequence, Set

from post_optimizer.config.container import AppContainer, build_default_container
from post_optimizer.constants import (
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_LANGUAGE,
    DEFAULT_PERSONA_ID,
    DEFAULT_PLATFORM_ID,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_VOICE_STRATEGY,
    DEFAULT_WARMTH_LEVEL,
    DEFAULT_WORKSPACE_ID,
    GLOSSARY_KINDS,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.core.glossary import (
    format_glossary_for_prompt,
    match_glossary_entries,
    merge_glossary_entries,
    normalize_phrase_key,
)
from post_optimizer.core.prompt_formatting import format_fact_vault_for_prompt
from post_optimizer.models import (
    CategoryConfig,
    FactVaultEntry,
    GlossaryEntry,
    Workspace,
)
from post_optimizer.platforms import (
    PLATFORM_PROFILES,
    get_persona_preset,
    get_platform_profile,
)
from post_optimizer.shared.text import slugify_workspace_id

logger = logging.getLogger(__name__)


def resolve_container(container: Optional[AppContainer] = None) -> AppContainer:
    """Return the injected `AppContainer` or construct the default active container."""
    return container if container is not None else build_default_container()


def resolve_workspace(
    workspace_id: Optional[str] = None,
    *,
    container: Optional[AppContainer] = None,
) -> Workspace:
    """Resolve `workspace_id` to a persisted `Workspace`, raising ValueError for unknown non-default IDs."""
    c = resolve_container(container)
    ws_id = (workspace_id or "").strip() or DEFAULT_WORKSPACE_ID
    ws = c.workspaces.get_workspace(ws_id)
    if ws is not None:
        return ws
    if ws_id != DEFAULT_WORKSPACE_ID:
        raise ValueError(f"Workspace '{ws_id}' not found.")
    raise ValueError(
        f"Default workspace '{DEFAULT_WORKSPACE_ID}' is missing from storage."
    )


def resolve_runtime_defaults(
    workspace: Workspace,
    *,
    platform_id: Optional[str] = None,
    persona_id: Optional[str] = None,
    language: Optional[str] = None,
    arabic_dialect: Optional[str] = None,
    register_pack_id: Optional[str] = None,
    warmth_level: Optional[str] = None,
    voice_strategy: Optional[str] = None,
    model: Optional[str] = None,
    evaluator_model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    container: Optional[AppContainer] = None,
) -> Dict[str, Any]:
    """Resolve effective platform, persona, dialect, pack, warmth, voice, and LM defaults."""
    c = resolve_container(container)
    settings = c.settings_rubrics.load_settings()
    ws_platforms = list(workspace.active_platforms or DEFAULT_ACTIVE_PLATFORMS)
    pid = (platform_id or "").strip() or (
        settings.get("platform_id")
        if workspace.id == DEFAULT_WORKSPACE_ID
        else ws_platforms[0]
    )
    if pid not in PLATFORM_PROFILES:
        pid = DEFAULT_PLATFORM_ID

    explicit_pack = (
        (register_pack_id or "").strip() if register_pack_id is not None else ""
    )
    if explicit_pack.lower() in ("none", "off"):
        resolved_pack_id = ""
    elif explicit_pack:
        resolved_pack_id = explicit_pack
    else:
        resolved_pack_id = (
            (workspace.default_register_pack or "").strip()
            or str(settings.get("register_pack_id") or "").strip()
        )
    register_pack = (
        c.register_packs.get_pack(resolved_pack_id) if resolved_pack_id else None
    )
    if resolved_pack_id and register_pack is None and explicit_pack:
        raise ValueError(f"Register pack '{resolved_pack_id}' not found.")

    explicit_warmth = (
        (warmth_level or "").strip() if warmth_level is not None else ""
    )
    if explicit_warmth.lower() in ("none", "off", "auto"):
        resolved_warmth = ""
    elif explicit_warmth:
        if explicit_warmth not in WARMTH_LEVEL_ORDER:
            raise ValueError(
                f"Invalid warmth_level '{explicit_warmth}'. Choose one of: {', '.join(WARMTH_LEVEL_ORDER)}."
            )
        resolved_warmth = explicit_warmth
    else:
        saved_warmth = str(
            settings.get("warmth_level") or DEFAULT_WARMTH_LEVEL
        ).strip()
        resolved_warmth = saved_warmth if saved_warmth in WARMTH_LEVEL_ORDER else ""

    return {
        "platform": get_platform_profile(pid),
        "persona": get_persona_preset(
            (persona_id or "").strip() or workspace.default_persona or DEFAULT_PERSONA_ID
        ),
        "language": (language or "").strip()
        or str(settings.get("language") or DEFAULT_LANGUAGE),
        "arabic_dialect": (arabic_dialect or "").strip()
        or (register_pack.dialect if register_pack else "")
        or workspace.default_dialect
        or str(settings.get("arabic_dialect") or DEFAULT_ARABIC_DIALECT),
        "register_pack_id": register_pack.id if register_pack else "",
        "register_pack": register_pack,
        "warmth_level": resolved_warmth,
        "voice_strategy": (voice_strategy or "").strip()
        or str(settings.get("voice_strategy") or DEFAULT_VOICE_STRATEGY),
        "model": (model or "").strip() or str(settings.get("selected_model")),
        "evaluator_model": (evaluator_model or "").strip()
        or (model or "").strip()
        or str(settings.get("evaluator_model") or settings.get("selected_model")),
        "adapter_key": (adapter_key or "").strip()
        or str(settings.get("adapter") or "xml"),
        "use_cache": bool(settings.get("use_cache", True)),
        "use_compiled_voice": bool(settings.get("use_compiled_voice", True)),
    }


def list_workspaces(*, container: Optional[AppContainer] = None) -> List[Workspace]:
    return resolve_container(container).workspaces.list_workspaces()


def get_workspace(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> Optional[Workspace]:
    return resolve_container(container).workspaces.get_workspace(workspace_id)


def create_workspace(
    name: str,
    *,
    active_platforms: Optional[Sequence[str]] = None,
    default_persona: str = DEFAULT_PERSONA_ID,
    default_dialect: str = DEFAULT_ARABIC_DIALECT,
    default_register_pack: str = DEFAULT_REGISTER_PACK_ID,
    container: Optional[AppContainer] = None,
) -> Workspace:
    c = resolve_container(container)
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Workspace name cannot be empty.")

    pack_id = (default_register_pack or "").strip()
    if pack_id and c.register_packs.get_pack(pack_id) is None:
        raise ValueError(f"Register pack '{pack_id}' not found.")

    existing_ids = {w.id for w in c.workspaces.list_workspaces()}
    ws_id = slugify_workspace_id(clean_name)
    base_id = ws_id
    suffix = 2
    while ws_id in existing_ids:
        ws_id = f"{base_id}_{suffix}"
        suffix += 1

    valid_platforms: List[str] = []
    seen_plats: Set[str] = set()
    for p in active_platforms or DEFAULT_ACTIVE_PLATFORMS:
        if p in PLATFORM_PROFILES and p not in seen_plats:
            seen_plats.add(p)
            valid_platforms.append(p)
    if not valid_platforms:
        valid_platforms = list(DEFAULT_ACTIVE_PLATFORMS)

    return c.workspaces.upsert_workspace(
        Workspace(
            id=ws_id,
            name=clean_name,
            active_platforms=valid_platforms,
            default_persona=default_persona,
            default_dialect=default_dialect,
            default_register_pack=pack_id,
        )
    )


def upsert_workspace(
    workspace: Workspace,
    *,
    container: Optional[AppContainer] = None,
) -> Workspace:
    return resolve_container(container).workspaces.upsert_workspace(workspace)


def delete_workspace(
    workspace_id: str,
    *,
    container: Optional[AppContainer] = None,
) -> bool:
    return resolve_container(container).workspaces.delete_workspace(workspace_id)


def list_facts(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> List[FactVaultEntry]:
    return resolve_container(container).knowledge.list_facts(workspace_id)


def get_fact_vault(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> Dict[str, Any]:
    c = resolve_container(container)
    ws = resolve_workspace(workspace_id, container=c)
    facts = c.knowledge.list_facts(ws.id)
    prompt_block, banned = format_fact_vault_for_prompt(facts)
    return {
        "workspace_id": ws.id,
        "workspace_name": ws.name,
        "facts_count": len(facts),
        "banned_phrases": banned,
        "prompt_grounding": prompt_block,
        "facts": [f.model_dump() for f in facts],
    }


def add_fact(
    *,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    category: str = "Product & Features",
    content: str = "",
    banned_phrases: Optional[Sequence[str]] = None,
    container: Optional[AppContainer] = None,
) -> FactVaultEntry:
    c = resolve_container(container)
    ws = resolve_workspace(workspace_id, container=c)
    clean_content = (content or "").strip()
    clean_banned = [str(p).strip() for p in (banned_phrases or []) if str(p).strip()]
    if not clean_content and not clean_banned:
        raise ValueError("Provide fact content or at least one banned phrase.")
    return c.knowledge.upsert_fact(
        FactVaultEntry(
            workspace_id=ws.id,
            category=(category or "Product & Features").strip(),
            content=clean_content,
            banned_phrases=clean_banned,
        )
    )


def upsert_fact(
    entry: FactVaultEntry,
    *,
    container: Optional[AppContainer] = None,
) -> FactVaultEntry:
    return resolve_container(container).knowledge.upsert_fact(entry)


def delete_fact(
    fact_id: int,
    *,
    container: Optional[AppContainer] = None,
) -> bool:
    return resolve_container(container).knowledge.delete_fact(int(fact_id))


def list_glossary(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> List[GlossaryEntry]:
    return resolve_container(container).knowledge.list_glossary(workspace_id)


def get_glossary(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    register_pack_id: Optional[str] = None,
    query_text: Optional[str] = None,
    *,
    container: Optional[AppContainer] = None,
) -> Dict[str, Any]:
    c = resolve_container(container)
    ws = resolve_workspace(workspace_id, container=c)
    pack_id = (
        (register_pack_id or "").strip()
        if register_pack_id is not None
        else (ws.default_register_pack or "").strip()
    )
    pack = c.register_packs.get_pack(pack_id) if pack_id else None
    ws_entries = c.knowledge.list_glossary(ws.id)
    merged = merge_glossary_entries(
        pack_entries=pack.glossary if pack else None,
        workspace_entries=ws_entries,
    )
    matched = match_glossary_entries(query_text, merged) if query_text else []
    return {
        "workspace_id": ws.id,
        "workspace_name": ws.name,
        "register_pack_id": pack.id if pack else "",
        "workspace_entries_count": len(ws_entries),
        "merged_entries_count": len(merged),
        "workspace_entries": [e.model_dump() for e in ws_entries],
        "merged_entries": [e.model_dump() for e in merged],
        "matched_entries": [e.model_dump() for e in matched],
        "matched_prompt_block": format_glossary_for_prompt(matched),
    }


def add_glossary_entry(
    source: str,
    target: str,
    *,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    variants: Optional[Sequence[str]] = None,
    kind: Optional[str] = None,
    priority: Optional[int] = None,
    container: Optional[AppContainer] = None,
) -> GlossaryEntry:
    c = resolve_container(container)
    ws = resolve_workspace(workspace_id, container=c)
    clean_source = (source or "").strip()
    clean_target = (target or "").strip()
    if not clean_source or not clean_target:
        raise ValueError("Both 'source' and 'target' are required for a glossary entry.")
    clean_variants = [str(v).strip() for v in (variants or []) if str(v).strip()]
    norm_source = normalize_phrase_key(clean_source)
    matches = [
        item
        for item in c.knowledge.list_glossary(ws.id)
        if normalize_phrase_key(item.source) == norm_source
    ]
    ranked_matches = sorted(
        matches,
        key=lambda item: (
            -int(item.priority),
            item.id if item.id is not None else float("inf"),
        ),
    )
    existing = ranked_matches[0] if ranked_matches else None
    if existing is not None:
        if variants is None:
            merged_variants: List[str] = []
            seen_variants: Set[str] = set()
            for item in ranked_matches:
                for raw_v in item.variants:
                    v = str(raw_v).strip()
                    if v and v.lower() not in seen_variants:
                        seen_variants.add(v.lower())
                        merged_variants.append(v)
            clean_variants = merged_variants
        resolved_kind = kind if kind is not None else existing.kind
        resolved_priority = priority if priority is not None else existing.priority
    else:
        resolved_kind = kind if kind is not None else "prefer_arabic"
        resolved_priority = priority if priority is not None else 75
    normalized_kind = str(resolved_kind or "").strip()
    fallback_kind = (
        existing.kind
        if existing is not None and existing.kind in GLOSSARY_KINDS
        else "prefer_arabic"
    )
    clean_kind = (
        normalized_kind if normalized_kind in GLOSSARY_KINDS else fallback_kind
    )
    saved = c.knowledge.upsert_glossary_entry(
        GlossaryEntry(
            id=existing.id if existing is not None else None,
            workspace_id=ws.id,
            source=clean_source,
            target=clean_target,
            variants=clean_variants,
            kind=clean_kind,  # type: ignore[arg-type]
            priority=max(1, min(100, int(resolved_priority))),
        )
    )
    deleted_dup_ids: List[int] = []
    for dup in ranked_matches:
        if dup.id is not None and dup.id != saved.id:
            if c.knowledge.delete_glossary_entry(dup.id):
                deleted_dup_ids.append(dup.id)
    if deleted_dup_ids:
        logger.info(
            "Collapsed %d legacy duplicate glossary entry/entries for '%s' in workspace '%s' "
            "(kept id=%s, deleted ids=%s)",
            len(deleted_dup_ids),
            clean_source,
            ws.id,
            saved.id,
            deleted_dup_ids,
        )
    return saved


def upsert_glossary_entry(
    entry: GlossaryEntry,
    *,
    container: Optional[AppContainer] = None,
) -> GlossaryEntry:
    return resolve_container(container).knowledge.upsert_glossary_entry(entry)


def delete_glossary_entry(
    entry_id: int,
    *,
    container: Optional[AppContainer] = None,
) -> bool:
    return resolve_container(container).knowledge.delete_glossary_entry(int(entry_id))


def load_platform_rubrics(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> Dict[str, List[CategoryConfig]]:
    return resolve_container(container).settings_rubrics.load_platform_rubrics(
        workspace_id
    )


def save_platform_rubrics(
    platform_categories: Dict[str, List[CategoryConfig]],
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> None:
    resolve_container(container).settings_rubrics.save_platform_rubrics(
        platform_categories, workspace_id
    )


def load_settings(*, container: Optional[AppContainer] = None) -> Dict[str, Any]:
    return resolve_container(container).settings_rubrics.load_settings()


def save_settings(
    settings: Dict[str, Any], *, container: Optional[AppContainer] = None
) -> None:
    resolve_container(container).settings_rubrics.save_settings(settings)
