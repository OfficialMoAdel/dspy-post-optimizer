"""
Pure-Python HTML presentation helpers for AI-slop/drift highlighting and word-level diffs (zero Streamlit).
Note: Uses lazy imports into `core.drift_gate` and `platforms` for Arabic pattern catalogs;
core modules must not import this module at top level.
"""

import difflib
import functools
import html
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from post_optimizer.constants import AI_SLOP_PHRASES_AR, AI_SLOP_PHRASES_EN
from post_optimizer.models import RegisterPack
from post_optimizer.shared.text import phrase_pattern


@functools.lru_cache(maxsize=16)
def _combined_phrase_regex(phrases: Tuple[str, ...]) -> re.Pattern[str]:
    deduped: List[str] = []
    seen: set[str] = set()
    for raw in phrases:
        cleaned = str(raw or "").strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            deduped.append(cleaned)
    if not deduped:
        return re.compile(r"(?!)")
    deduped.sort(key=len, reverse=True)
    sub_patterns = [phrase_pattern(p).pattern for p in deduped]
    return re.compile("|".join(f"(?:{pat})" for pat in sub_patterns), re.IGNORECASE)


def pack_highlight_kwargs(
    register_pack: Optional[RegisterPack],
    *,
    warmth_level: Optional[str] = None,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute AI-slop / formal-drift highlighter keyword arguments for a Register Pack."""
    if (language or "").strip().lower() == "en":
        return {"anti_bot_patterns": []}
    if register_pack is None:
        return {}
    from post_optimizer.core.drift_gate import is_colloquial_dialect
    from post_optimizer.platforms import resolve_effective_dialect

    rules = register_pack.drift_rules
    effective_dialect = resolve_effective_dialect(
        arabic_dialect=register_pack.dialect,
        register_pack=register_pack,
        warmth_level=warmth_level,
    )
    is_colloquial = is_colloquial_dialect(effective_dialect)
    return {
        "anti_bot_patterns": list(rules.anti_bot_patterns) if rules.anti_bot_patterns else None,
        "formal_drift_markers": (
            list(rules.formal_drift_markers)
            if is_colloquial and rules.formal_drift_markers
            else None
        ),
        "over_colloquial_markers": (
            list(rules.over_colloquial_markers) if rules.over_colloquial_markers else None
        ),
    }


def render_ai_slop_highlighted_html(
    text: str,
    extra_phrases: Optional[Sequence[str]] = None,
    anti_bot_patterns: Optional[Sequence[str]] = None,
    formal_drift_markers: Optional[Sequence[str]] = None,
    over_colloquial_markers: Optional[Sequence[str]] = None,
) -> Tuple[str, List[str]]:
    """
    Escape `text` safely for HTML and highlight:
    - Structural anti-bot patterns (`<mark class="bot-pattern-mark">`)
    - Arabic/English AI-slop clichés & banned phrases (`<mark class="slop-mark">`)
    - Formal-drift markers inside colloquial packs (`<mark class="drift-mark">`)
    - Over-colloquial / pushy hype markers (`<mark class="colloquial-mark">`)
    Returns `(safe_html, matched_phrases)`.
    """
    if not text:
        return "", []

    from post_optimizer.core.drift_gate import (
        DEFAULT_ANTI_BOT_PATTERNS,
        MSA_RELATIVE_RE,
        compile_arabic_tolerant_pattern,
    )

    catalog: List[str] = list(AI_SLOP_PHRASES_AR) + list(AI_SLOP_PHRASES_EN)
    if extra_phrases:
        catalog.extend(extra_phrases)

    deduped: List[str] = []
    seen: set[str] = set()
    for item in catalog:
        cleaned = str(item or "").strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            deduped.append(cleaned)
    deduped.sort(key=len, reverse=True)

    spans: List[Tuple[int, int, str, str]] = []

    def _add_match(start: int, end: int, css_cls: str, tooltip: str) -> None:
        if end <= start:
            return
        for s_start, s_end, _, _ in spans:
            if not (end <= s_start or start >= s_end):
                return
        spans.append((start, end, css_cls, tooltip))

    bot_list = (
        list(anti_bot_patterns)
        if anti_bot_patterns is not None
        else list(DEFAULT_ANTI_BOT_PATTERNS)
    )
    for pat in bot_list:
        for m in compile_arabic_tolerant_pattern(pat).finditer(text):
            _add_match(
                m.start(),
                m.end(),
                "bot-pattern-mark",
                "Anti-bot structural template — rewrite directly",
            )

    if deduped:
        combined = _combined_phrase_regex(tuple(deduped))
        for m in combined.finditer(text):
            _add_match(
                m.start(),
                m.end(),
                "slop-mark",
                "AI cliché — consider rewriting",
            )

    if formal_drift_markers:
        for marker in formal_drift_markers:
            for m in compile_arabic_tolerant_pattern(marker).finditer(text):
                _add_match(
                    m.start(),
                    m.end(),
                    "drift-mark",
                    "Formal MSA drift — consider warmer phrasing",
                )
        rel_matches = list(MSA_RELATIVE_RE.finditer(text))
        if len(rel_matches) >= 2:
            for m in rel_matches:
                _add_match(
                    m.start(),
                    m.end(),
                    "drift-mark",
                    "Repeated formal relative pronoun — consider اللي",
                )

    if over_colloquial_markers:
        for marker in over_colloquial_markers:
            for m in compile_arabic_tolerant_pattern(marker).finditer(text):
                _add_match(
                    m.start(),
                    m.end(),
                    "colloquial-mark",
                    "Over-colloquial / pushy hype — keep tone calm",
                )

    if not spans:
        return html.escape(text), []

    spans.sort(key=lambda item: item[0])

    out_chunks: List[str] = []
    matched: List[str] = []
    matched_seen: set[str] = set()
    last_end = 0

    for start, end, css_cls, tooltip in spans:
        if start > last_end:
            out_chunks.append(html.escape(text[last_end:start]))
        seg = text[start:end]
        out_chunks.append(
            f'<mark class="{css_cls}" title="{html.escape(tooltip)}">{html.escape(seg)}</mark>'
        )
        key = seg.lower()
        if key not in matched_seen:
            matched_seen.add(key)
            matched.append(seg)
        last_end = end

    if last_end < len(text):
        out_chunks.append(html.escape(text[last_end:]))

    return "".join(out_chunks), matched


def render_word_diff_html(original: str, optimized: str) -> str:
    """Word-level HTML diff that preserves line breaks and paragraph structure."""
    token_re = re.compile(r"\S+|\n+")
    orig_tokens = token_re.findall(original)
    opt_tokens = token_re.findall(optimized)
    matcher = difflib.SequenceMatcher(None, orig_tokens, opt_tokens)

    def _join_tokens(tokens: Sequence[str]) -> str:
        out: List[str] = []
        for tok in tokens:
            if tok.startswith("\n"):
                out.append(tok)
            else:
                if out and not out[-1].endswith("\n"):
                    out.append(" ")
                out.append(tok)
        return "".join(out)

    parts: List[str] = []

    def _append_chunk(chunk_html: str, starts_with_nl: bool) -> None:
        prev_ends_nl = bool(parts) and (
            parts[-1].endswith("\n") or parts[-1].endswith("\n</span>")
        )
        if parts and not starts_with_nl and not prev_ends_nl:
            parts.append(" ")
        parts.append(chunk_html)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            raw = _join_tokens(orig_tokens[i1:i2])
            _append_chunk(html.escape(raw), raw.startswith("\n"))
        elif tag == "delete":
            raw = _join_tokens(orig_tokens[i1:i2])
            if raw.strip():
                _append_chunk(
                    f'<span class="diff-del">{html.escape(raw)}</span>',
                    raw.startswith("\n"),
                )
            else:
                parts.append(raw)
        elif tag == "insert":
            raw = _join_tokens(opt_tokens[j1:j2])
            if raw.strip():
                _append_chunk(
                    f'<span class="diff-add">{html.escape(raw)}</span>',
                    raw.startswith("\n"),
                )
            else:
                parts.append(raw)
        elif tag == "replace":
            rem = _join_tokens(orig_tokens[i1:i2])
            add = _join_tokens(opt_tokens[j1:j2])
            if rem.strip():
                _append_chunk(
                    f'<span class="diff-del">{html.escape(rem)}</span>',
                    rem.startswith("\n"),
                )
            if add.strip():
                _append_chunk(
                    f'<span class="diff-add">{html.escape(add)}</span>',
                    add.startswith("\n"),
                )
            elif add:
                parts.append(add)
    return "".join(parts)


__all__ = [
    "pack_highlight_kwargs",
    "render_ai_slop_highlighted_html",
    "render_word_diff_html",
]
