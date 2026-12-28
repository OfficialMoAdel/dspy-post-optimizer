"""Deterministic zero-cost post validation service (constraints, banned phrases, AI-slop, Drift Gate)."""

from typing import List, Optional, Sequence, Union

from pydantic import BaseModel, Field

from post_optimizer.config.container import AppContainer
from post_optimizer.constants import (
    DEFAULT_PLATFORM_ID,
    DEFAULT_WORKSPACE_ID,
    THREAD_NUMBERING_RESERVE,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.core.drift_gate import evaluate_drift
from post_optimizer.core.prompt_formatting import format_fact_vault_for_prompt
from post_optimizer.core.validators import PostValidator
from post_optimizer.models import DriftReport
from post_optimizer.platforms import get_platform_profile
from post_optimizer.services.workspaces import resolve_container, resolve_workspace
from post_optimizer.shared.text import detect_ai_slop, find_banned_phrases


class PostValidationOutcome(BaseModel):
    """Structured result of deterministic `$0` post validation."""

    platform_id: str
    workspace_id: str
    register_pack_id: str = ""
    is_valid: bool
    effective_length: int
    max_chars: int
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    banned_phrases_found: List[str] = Field(default_factory=list)
    ai_slop_found: List[str] = Field(default_factory=list)
    drift_report: DriftReport


def validate_post(
    content: Union[str, Sequence[str]],
    *,
    platform_id: str = DEFAULT_PLATFORM_ID,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    extra_banned_phrases: Optional[Sequence[str]] = None,
    register_pack_id: Optional[str] = None,
    warmth_level: Optional[str] = None,
    language: Optional[str] = None,
    container: Optional[AppContainer] = None,
) -> PostValidationOutcome:
    """Validate a draft against platform rules, Fact Vault banned phrases, AI-slop, and Drift Gate."""
    c = resolve_container(container)
    ws = resolve_workspace(workspace_id, container=c)
    prof = get_platform_profile(platform_id)

    explicit_pack = (
        (register_pack_id or "").strip() if register_pack_id is not None else ""
    )
    if explicit_pack.lower() in ("none", "off"):
        resolved_pack_id = ""
    elif explicit_pack:
        resolved_pack_id = explicit_pack
    else:
        resolved_pack_id = (ws.default_register_pack or "").strip()
    active_pack = c.register_packs.get_pack(resolved_pack_id) if resolved_pack_id else None
    if resolved_pack_id and active_pack is None and explicit_pack:
        raise ValueError(f"Register pack '{resolved_pack_id}' not found.")

    resolved_warmth = (warmth_level or "").strip()
    if resolved_warmth.lower() in ("none", "off", "auto"):
        resolved_warmth = ""
    elif resolved_warmth and resolved_warmth not in WARMTH_LEVEL_ORDER:
        raise ValueError(
            f"Invalid warmth_level '{resolved_warmth}'. Choose one of: {', '.join(WARMTH_LEVEL_ORDER)}."
        )
    resolved_lang = (language or "").strip() or None

    facts = c.knowledge.list_facts(ws.id)
    _, ws_banned = format_fact_vault_for_prompt(facts)
    combined_banned = list(ws_banned)
    seen_banned = {b.lower() for b in combined_banned}
    for phrase in extra_banned_phrases or []:
        p = str(phrase or "").strip()
        if p and p.lower() not in seen_banned:
            seen_banned.add(p.lower())
            combined_banned.append(p)

    if prof.kind == "multi" or isinstance(content, (list, tuple)):
        parts = (
            [str(p) for p in content]
            if isinstance(content, (list, tuple))
            else [
                p.strip()
                for p in str(content).replace("\r\n", "\n").split("\n---\n")
                if p.strip()
            ]
        )
        per_item = (
            prof.max_chars - THREAD_NUMBERING_RESERVE
            if prof.id == "x_thread"
            else prof.max_chars
        )
        val = PostValidator.validate_multi(
            parts,
            platform=prof,
            custom_max_chars=per_item,
            banned_phrases=combined_banned,
            register_pack=active_pack,
            warmth_level=resolved_warmth or None,
            language=resolved_lang,
        )
        joined = "\n\n".join(parts)
    else:
        text = str(content or "")
        val = PostValidator.validate_single(
            text,
            platform=prof,
            banned_phrases=combined_banned,
            register_pack=active_pack,
            warmth_level=resolved_warmth or None,
            language=resolved_lang,
        )
        joined = text

    drift_report = evaluate_drift(
        joined,
        register_pack=active_pack,
        warmth_level=resolved_warmth or None,
        language=resolved_lang,
    )
    return PostValidationOutcome(
        platform_id=prof.id,
        workspace_id=ws.id,
        register_pack_id=active_pack.id if active_pack else "",
        is_valid=val.is_valid,
        effective_length=val.effective_length,
        max_chars=val.max_chars,
        errors=val.errors,
        warnings=val.warnings,
        banned_phrases_found=find_banned_phrases(joined, combined_banned),
        ai_slop_found=detect_ai_slop(joined),
        drift_report=drift_report,
    )
