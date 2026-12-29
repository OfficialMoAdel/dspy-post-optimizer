"""
Prompt context assembly and formatting utilities for DSPy modules (zero Streamlit dependency).
Lives in `core/` so `core/glossary.py` and `core/register_packs.py` are consumed within the same layer,
keeping `platforms.py` a pure leaf catalog of static presets.
"""

import re
from typing import List, Optional, Sequence, Tuple

from post_optimizer.constants import DEFAULT_ARABIC_DIALECT, MAX_SCORE
from post_optimizer.core.glossary import (
    format_glossary_for_prompt,
    match_glossary_entries,
    merge_glossary_entries,
)
from post_optimizer.core.register_packs import (
    format_register_pack_context,
    prompt_warmth_label,
)
from post_optimizer.models import (
    CategoryConfig,
    EvaluationResult,
    FactVaultEntry,
    FailedAttempt,
    GlossaryEntry,
    PersonaPreset,
    PlatformProfile,
    RegisterPack,
)
from post_optimizer.platforms import (
    get_arabic_dialect_preset,
    get_warmth_preset,
    resolve_effective_dialect,
)

_URL_PRESENT_RE = re.compile(
    r"https?://[^\s<>\"'()]+|(?<![A-Za-z0-9_])www\.[^\s<>\"'()]+",
    re.IGNORECASE,
)
_OBSIDIAN_LINK_RE = re.compile(r"\[\[[^\]]+\]\]")
_METRICS_PRESENT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?%?(?:\s*(?:EGP|USD|\$|جنيه|ساعة|دقيقة|ms|x))?\b"
)


def format_fact_vault_for_prompt(
    facts: Optional[Sequence[FactVaultEntry]],
) -> Tuple[str, List[str]]:
    """
    Compile workspace Fact Vault entries into a deterministic grounding prompt block
    and a deduplicated list of banned phrases for PostValidator enforcement.
    """
    if not facts:
        return "", []

    fact_lines: List[str] = []
    banned: List[str] = []
    seen_banned: set[str] = set()

    for entry in facts:
        content = (entry.content or "").strip()
        if content:
            cat = (entry.category or "Fact").strip()
            fact_lines.append(f"- [{cat}]: {content}")
        for raw_bp in entry.banned_phrases or []:
            bp = str(raw_bp or "").strip()
            if bp and bp.lower() not in seen_banned:
                seen_banned.add(bp.lower())
                banned.append(bp)

    blocks: List[str] = []
    if fact_lines:
        blocks.append(
            "Verified Brand Facts (Fact Vault — treat as ground truth for features, pricing, links, "
            "audience, and DM/contact instructions; NEVER contradict or invent facts):\n"
            + "\n".join(fact_lines)
        )
    if banned:
        blocks.append(
            "STRICTLY BANNED PHRASES (NEVER include any of these words/phrases): "
            + ", ".join(banned)
        )

    return "\n\n".join(blocks), banned


def format_categories_for_prompt(categories: List[CategoryConfig]) -> List[str]:
    return [f"{i + 1}. {cat.formatted_label()}" for i, cat in enumerate(categories)]


def format_evaluation_for_generator(evaluation: Optional[EvaluationResult]) -> str:
    if not evaluation or not evaluation.evaluations:
        return ""
    lines = [f"Overall Weighted Score: {evaluation.weighted_score():.2f}/{MAX_SCORE}"]
    for ev in evaluation.evaluations:
        lines.append(f"- {ev.category} ({ev.score}/{MAX_SCORE}): {ev.reasoning}")
    return "\n".join(lines)


def format_failed_attempts(failed_attempts: List[FailedAttempt]) -> str:
    if not failed_attempts:
        return "None yet."
    lines = []
    for attempt in failed_attempts:
        lines.append(
            f"- Attempt #{attempt.iteration} (Score {attempt.score:.2f}): "
            f'"{attempt.content_preview}" -> Why it failed: {attempt.key_critique}'
        )
    return "\n".join(lines)


def extract_weakest_critique(evaluation: EvaluationResult) -> str:
    weakest = min(evaluation.evaluations, key=lambda ev: ev.score)
    return f"{weakest.category} ({weakest.score}/{MAX_SCORE}): {weakest.reasoning}"


def format_style_examples(
    style_examples: Optional[List[str]],
    platform_context: str = "",
) -> str:
    parts: List[str] = []
    if platform_context.strip():
        parts.append(platform_context.strip())
    if style_examples:
        cleaned = [ex.strip() for ex in style_examples if ex and ex.strip()]
        if cleaned:
            parts.append("Author Style Examples:\n" + "\n---\n".join(cleaned))
    if not parts:
        return "No style examples provided; write in a clear, direct, human voice."
    return "\n\n".join(parts)


def format_thread_for_prompt(tweets: List[str], item_label: str = "Part") -> str:
    total = len(tweets)
    return "\n\n".join(
        f"[{item_label} {i + 1}/{total}]\n{t}" for i, t in enumerate(tweets)
    )


def build_conditional_policy_lines(
    platform: PlatformProfile,
    input_text: str = "",
) -> List[str]:
    """Return lean conditional rules injected ONLY when triggered by features in `input_text`."""
    text = (input_text or "").strip()
    if not text:
        return []

    rules: List[str] = []
    if platform.counts_urls_as_23 and _URL_PRESENT_RE.search(text):
        rules.append(
            "Conditional URL Rule: Every URL in X counts as 23 characters via t.co — budget remaining characters accordingly."
        )
    if _OBSIDIAN_LINK_RE.search(text):
        rules.append(
            "Conditional Obsidian Rule: Convert any [[wikilink|label]] or [[wikilink]] into clean natural text with zero raw [[...]] brackets."
        )
    if _METRICS_PRESENT_RE.search(text):
        rules.append(
            "Conditional Numbers Rule: Preserve concrete numbers, prices, and percentages from input_text verbatim — never invent or alter figures."
        )
    return rules


def build_platform_context_note(
    platform: PlatformProfile,
    persona: PersonaPreset,
    language: str = "auto",
    arabic_dialect: str = DEFAULT_ARABIC_DIALECT,
    fact_vault_text: str = "",
    register_pack: Optional[RegisterPack] = None,
    input_text: str = "",
    workspace_glossary: Optional[Sequence[GlossaryEntry]] = None,
    warmth_level: Optional[str] = None,
    dialect_override: Optional[str] = None,
) -> str:
    """Build concise platform + persona + language + dialect + Warmth Dial + Register Pack + conditional Glossary + Fact Vault guidance."""
    warmth_resolved_dialect: str = resolve_effective_dialect(
        arabic_dialect=arabic_dialect,
        register_pack=register_pack,
        warmth_level=warmth_level,
        dialect_override=None,
    )
    clean_dialect_override: str = (dialect_override or "").strip()
    effective_dialect: str = clean_dialect_override or warmth_resolved_dialect
    warmth_conflicts_override: bool = False
    if clean_dialect_override and warmth_level:
        warmth_for_override = resolve_effective_dialect(
            arabic_dialect=effective_dialect,
            register_pack=None,
            warmth_level=warmth_level,
            dialect_override=None,
        )
        warmth_conflicts_override = warmth_for_override != effective_dialect
    dialect = get_arabic_dialect_preset(effective_dialect)
    warmth_preset = get_warmth_preset(warmth_level)
    lang_norm = (language or "").strip().lower()
    is_strict_english = lang_norm == "en"
    if lang_norm == "ar":
        lang_rule = (
            f"Output Language: Write strictly in natural Arabic (العربية). "
            f"Arabic Dialect Style ({dialect.label}): {dialect.guidance}"
        )
    elif is_strict_english:
        lang_rule = "Output Language: Write strictly in natural, fluent English."
    else:
        lang_rule = (
            "Output Language: Strictly match the language of input_text "
            "(if Arabic -> write in Arabic; if English -> write in English). "
            f"When writing in Arabic, use {dialect.label}: {dialect.guidance}"
        )

    fold_line = (
        f"Above-the-Fold Rule: Keep the opening hook <= {platform.hook_fold_chars} characters before the first line break."
        if platform.hook_fold_chars
        else ""
    )

    lines = [
        f"Target Platform: {platform.name} (hard max {platform.max_chars} chars per {platform.item_label.lower()}).",
        f"Platform Formatting Rules: {platform.formatting_rules}",
    ]
    if fold_line:
        lines.append(fold_line)
    lines.append(
        f"Voice Persona ({persona.label}): {persona.voice_guidance} {persona.cta_style}"
    )
    lines.append(lang_rule)

    if (
        warmth_preset is not None
        and not is_strict_english
        and not warmth_conflicts_override
    ):
        pack_dialect = register_pack.dialect if register_pack is not None else effective_dialect
        pack_warmth_lbl = (
            prompt_warmth_label(register_pack.warmth_level, pack_dialect)
            if register_pack is not None
            else ""
        )
        tuned_warmth_lbl = prompt_warmth_label(warmth_preset.id, effective_dialect)
        override_note = (
            f" (User tuned dial from pack default '{pack_warmth_lbl}' to '{tuned_warmth_lbl}' — respect this reader distance while keeping pack glossary & rules.)"
            if register_pack is not None and register_pack.warmth_level != warmth_preset.id
            else ""
        )
        lines.append(
            f"Warmth / Register Dial ({warmth_preset.label}): {warmth_preset.guidance}{override_note}"
        )

    if register_pack is not None and not is_strict_english:
        lines.append("")
        effective_pack_warmth: Optional[str] = (
            None
            if warmth_conflicts_override
            else (warmth_preset.id if warmth_preset else None)
        )
        suppress_pack_warmth: bool = warmth_conflicts_override
        if not suppress_pack_warmth and clean_dialect_override and effective_pack_warmth is None:
            pack_default_dialect = resolve_effective_dialect(
                arabic_dialect=effective_dialect,
                register_pack=None,
                warmth_level=register_pack.warmth_level,
                dialect_override=None,
            )
            suppress_pack_warmth = pack_default_dialect != effective_dialect
        lines.append(
            format_register_pack_context(
                register_pack,
                platform.id,
                warmth_override=effective_pack_warmth,
                dialect_override=effective_dialect,
                suppress_warmth=suppress_pack_warmth,
            )
        )

    if input_text and (
        (register_pack is not None and register_pack.glossary)
        or workspace_glossary
    ):
        merged_glossary = merge_glossary_entries(
            pack_entries=register_pack.glossary if register_pack else None,
            workspace_entries=workspace_glossary,
        )
        if is_strict_english:
            merged_glossary = [
                g for g in merged_glossary if g.kind in ("keep_english", "brand_term")
            ]
        matched_glossary = match_glossary_entries(input_text, merged_glossary)
        glossary_block = format_glossary_for_prompt(matched_glossary)
        if glossary_block:
            lines.append("")
            lines.append(glossary_block)

    conditional_lines = build_conditional_policy_lines(platform, input_text=input_text)
    if conditional_lines:
        lines.append("")
        lines.extend(conditional_lines)

    if fact_vault_text and fact_vault_text.strip():
        lines.append("")
        lines.append(fact_vault_text.strip())
    return "\n".join(lines)
