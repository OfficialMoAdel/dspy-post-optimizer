"""
Helper utilities for text validation, RTL/Arabic detection, LM history token tracking,
platform-aware length checks, category normalization, diffing, and formatting (v8).
"""

import difflib
import hashlib
import html
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from post_optimizer.constants import (
    AI_PREAMBLE_PREFIXES,
    AI_SLOP_PHRASES_AR,
    AI_SLOP_PHRASES_EN,
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_ADAPTER,
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_ENABLE_STREAMING,
    DEFAULT_FREE_MODELS_ONLY,
    DEFAULT_LANGUAGE,
    DEFAULT_OPTIMIZATION_STRATEGY,
    DEFAULT_PARALLEL_ANGLES,
    DEFAULT_PERSONA_ID,
    DEFAULT_PLATFORM_ID,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_STUDIO_MODE,
    DEFAULT_USE_COMPILED_VOICE,
    DEFAULT_VOICE_STRATEGY,
    DEFAULT_WARMTH_LEVEL,
    DEFAULT_WORKSPACE_ID,
    MAX_SCORE,
    THREAD_NUMBERING_RESERVE,
    TWEET_MAX_LENGTH,
    TWITTER_URL_LENGTH,
)
from post_optimizer.models import (
    CategoryConfig,
    EvaluationResult,
    FactVaultEntry,
    FailedAttempt,
    ModelPricing,
    PlatformProfile,
    TokenUsage,
)

URL_REGEX = re.compile(r"https?://[^\s<>\"'()]+|www\.[^\s<>\"'()]+", re.IGNORECASE)
URL_TRAILING_PUNCT = ".,!?;:]}"
LEADING_NUM_REGEX = re.compile(
    r"^\s*(?:\d+/\d+|\d+[.)]|Slide\s+\d+[:.)\-]?)\s*", re.IGNORECASE
)
NUMBERED_LIST_LINE2_REGEX = re.compile(r"\n\s*2[.)]\s")
ARABIC_CHAR_REGEX = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")


def is_rtl_text(text: str) -> bool:
    """Detect whether text is primarily Arabic/RTL using alphabetic character ratio."""
    if not text:
        return False
    arabic_chars = len(ARABIC_CHAR_REGEX.findall(text))
    if arabic_chars == 0:
        return False
    total_alpha = sum(1 for ch in text if ch.isalpha())
    if total_alpha == 0:
        return False
    return (arabic_chars / total_alpha) > 0.25


def _parse_usage_obj(raw_usage: Any) -> Tuple[int, int, int]:
    if raw_usage is None:
        return 0, 0, 0
    if isinstance(raw_usage, dict):
        p = int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0)
        c = int(
            raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0
        )
        t = int(raw_usage.get("total_tokens") or (p + c))
        return p, c, t
    p = int(
        getattr(raw_usage, "prompt_tokens", None)
        or getattr(raw_usage, "input_tokens", None)
        or 0
    )
    c = int(
        getattr(raw_usage, "completion_tokens", None)
        or getattr(raw_usage, "output_tokens", None)
        or 0
    )
    t = int(getattr(raw_usage, "total_tokens", None) or (p + c))
    return p, c, t


def _is_entry_cache_hit(entry: Dict[str, Any]) -> bool:
    """Accurately detect cache hits without mistaking zero-usage free models for cache hits."""
    if entry.get("cache_hit") is True:
        return True
    resp = entry.get("response")
    if isinstance(resp, dict):
        if resp.get("cache_hit") is True:
            return True
        hidden = resp.get("_hidden_params")
        if isinstance(hidden, dict) and hidden.get("cache_hit") is True:
            return True
    elif resp is not None:
        if getattr(resp, "cache_hit", False) is True:
            return True
        hidden = getattr(resp, "_hidden_params", None)
        if isinstance(hidden, dict) and hidden.get("cache_hit") is True:
            return True
    return False


def _entry_cost_usd(
    entry: Dict[str, Any],
    prompt_tokens: int,
    completion_tokens: int,
    lm_model: str = "",
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> float:
    raw_cost = entry.get("cost")
    if isinstance(raw_cost, (int, float)) and raw_cost > 0:
        return float(raw_cost)
    if pricing_map and lm_model:
        pricing = pricing_map.get(lm_model)
        if pricing is not None and not pricing.is_free:
            return (
                prompt_tokens * pricing.prompt_per_token
                + completion_tokens * pricing.completion_per_token
            )
    return 0.0


def _usage_from_history_entries(
    entries: Sequence[Any],
    lm_model: str = "",
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> TokenUsage:
    prompt_t = 0
    comp_t = 0
    total_t = 0
    calls = 0
    cached_calls = 0
    cost_usd = 0.0

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        usage_raw = entry.get("usage")
        if not usage_raw:
            resp = entry.get("response")
            if isinstance(resp, dict):
                usage_raw = resp.get("usage")
            elif resp is not None:
                usage_raw = getattr(resp, "usage", None)

        p, c, t = _parse_usage_obj(usage_raw)
        is_cached = _is_entry_cache_hit(entry)
        if is_cached:
            cached_calls += 1
        elif t > 0:
            prompt_t += p
            comp_t += c
            total_t += t
            calls += 1
            entry_model = str(entry.get("model") or lm_model or "")
            cost_usd += _entry_cost_usd(
                entry, p, c, lm_model=entry_model, pricing_map=pricing_map
            )
        else:
            # Count as a non-cached call with unreported token usage (common on free endpoints)
            calls += 1

    return TokenUsage(
        prompt_tokens=prompt_t,
        completion_tokens=comp_t,
        total_tokens=total_t,
        calls=calls,
        cached_calls=cached_calls,
        cost_usd=round(cost_usd, 8),
    )


def snapshot_lm_history(*lms: Any) -> Dict[int, int]:
    """Snapshot per-LM isolated history lengths (never touches process-global GLOBAL_HISTORY)."""
    per_lm: Dict[int, int] = {}
    for lm in lms:
        if lm is not None and hasattr(lm, "history") and isinstance(lm.history, list):
            per_lm[id(lm)] = len(lm.history)
    return per_lm


def collect_lm_history_usage(
    snapshot: Union[Dict[int, int], Tuple[int, Dict[int, int]]],
    *lms: Any,
    fallback_usage: Optional[TokenUsage] = None,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> TokenUsage:
    """Collect token usage and USD cost strictly from isolated per-LM `.history` slices."""
    per_lm_start = snapshot[1] if isinstance(snapshot, tuple) else snapshot

    combined = TokenUsage()
    seen_lm_ids: set[int] = set()
    for lm in lms:
        if lm is None or id(lm) in seen_lm_ids:
            continue
        seen_lm_ids.add(id(lm))
        if hasattr(lm, "history") and isinstance(lm.history, list):
            start_idx = per_lm_start.get(id(lm), 0)
            if len(lm.history) > start_idx:
                lm_model = str(getattr(lm, "model", "") or "")
                combined = combined + _usage_from_history_entries(
                    lm.history[start_idx:],
                    lm_model=lm_model,
                    pricing_map=pricing_map,
                )

    if combined.total_tokens > 0 or combined.cached_calls > 0 or combined.calls > 0:
        return combined
    if fallback_usage is not None:
        if pricing_map and fallback_usage.cost_usd == 0.0 and fallback_usage.total_tokens > 0:
            for lm in lms:
                lm_model = str(getattr(lm, "model", "") or "")
                if lm_model in pricing_map and not pricing_map[lm_model].is_free:
                    p = pricing_map[lm_model]
                    cost = (
                        fallback_usage.prompt_tokens * p.prompt_per_token
                        + fallback_usage.completion_tokens * p.completion_per_token
                    )
                    return fallback_usage.model_copy(update={"cost_usd": round(cost, 8)})
        return fallback_usage
    return TokenUsage()


def extract_prediction_usage(pred: Any) -> TokenUsage:
    if pred is None or not hasattr(pred, "get_lm_usage"):
        return TokenUsage()
    try:
        raw_usage = pred.get_lm_usage()
    except Exception:
        return TokenUsage()

    if not isinstance(raw_usage, dict) or not raw_usage:
        return TokenUsage()

    prompt_t = 0
    comp_t = 0
    total_t = 0
    calls = 0
    for stats in raw_usage.values():
        p, c, t = _parse_usage_obj(stats)
        if t > 0:
            prompt_t += p
            comp_t += c
            total_t += t
            calls += 1

    return TokenUsage(
        prompt_tokens=prompt_t,
        completion_tokens=comp_t,
        total_tokens=total_t,
        calls=calls,
    )


def normalize_categories(
    categories: Sequence[Union[CategoryConfig, Dict[str, Any], str]],
) -> List[CategoryConfig]:
    normalized: List[CategoryConfig] = []
    for item in categories:
        if isinstance(item, CategoryConfig):
            normalized.append(item)
        elif isinstance(item, dict):
            normalized.append(CategoryConfig(**item))
        elif isinstance(item, str) and item.strip():
            raw = item.strip()
            if " - " in raw:
                name, desc = raw.split(" - ", 1)
                normalized.append(
                    CategoryConfig(name=name.strip(), description=desc.strip())
                )
            else:
                normalized.append(CategoryConfig(name=raw, description=""))
    return normalized


def clean_tweet_text(tweet: str) -> str:
    text = (tweet or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        quote = text[0]
        inner = text[1:-1]
        # Strip only true outer wrapper quotes (not '"Hello" and "World"')
        if quote not in inner:
            text = inner.strip()
    return text


def _x_weighted_char_length(text: str) -> int:
    """Count characters using X's weighted rules (emojis/CJK/wide chars count as 2)."""
    total = 0
    for ch in text:
        cp = ord(ch)
        if (
            cp >= 0x10000
            or 0x2600 <= cp <= 0x27BF
            or unicodedata.east_asian_width(ch) in ("W", "F")
        ):
            total += 2
        else:
            total += 1
    return total


def tweet_effective_length(tweet: str, counts_urls_as_23: bool = True) -> int:
    text = clean_tweet_text(tweet)
    if not counts_urls_as_23:
        return len(text)

    # Replace each URL (excluding trailing sentence punctuation) while preserving trailing punctuation length
    parts: List[str] = []
    url_count = 0
    last_end = 0
    for match in URL_REGEX.finditer(text):
        raw_url = match.group(0)
        trimmed_url = raw_url.rstrip(URL_TRAILING_PUNCT)
        trailing = raw_url[len(trimmed_url) :]
        parts.append(text[last_end : match.start()])
        if trimmed_url:
            url_count += 1
            parts.append(trailing)
        else:
            parts.append(raw_url)
        last_end = match.end()
    parts.append(text[last_end:])

    non_url_text = "".join(parts)
    return _x_weighted_char_length(non_url_text) + url_count * TWITTER_URL_LENGTH


def platform_effective_length(
    text: str, platform: Optional[PlatformProfile] = None
) -> int:
    counts_23 = platform.counts_urls_as_23 if platform is not None else True
    return tweet_effective_length(text, counts_urls_as_23=counts_23)


def has_ai_preamble(tweet: str) -> bool:
    lower = clean_tweet_text(tweet).lower()
    return any(lower.startswith(prefix) for prefix in AI_PREAMBLE_PREFIXES)


_ARABIC_DIACRITIC_CHAR_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ARABIC_LETTER_CHAR_RE = re.compile(r"[\u0621-\u064A]")
_ARABIC_DIAC_OPT = r"[\u064B-\u065F\u0670\u0640]*"


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    """
    Build a case-insensitive regex matching English word boundaries and Arabic phrases
    tolerantly across hamza/alef variants (ا/أ/إ/آ/ٱ), teh marbuta (ة/ه), alef maqsura (ى/ي),
    diacritics/tatweel, and whitespace runs.
    """
    cleaned = phrase.strip()
    if not cleaned:
        return re.compile(r"(?!)")

    pieces: List[str] = []
    idx = 0
    length = len(cleaned)
    while idx < length:
        ch = cleaned[idx]
        if ch.isspace():
            while idx < length and cleaned[idx].isspace():
                idx += 1
            pieces.append(r"\s+")
            continue
        if _ARABIC_DIACRITIC_CHAR_RE.match(ch):
            idx += 1
            continue
        if ch in "اأإآٱ":
            pieces.append("[اأإآٱ]" + _ARABIC_DIAC_OPT)
        elif ch in "يى":
            pieces.append("[يى]" + _ARABIC_DIAC_OPT)
        elif ch in "هة":
            pieces.append("[هة]" + _ARABIC_DIAC_OPT)
        elif _ARABIC_LETTER_CHAR_RE.match(ch):
            pieces.append(re.escape(ch) + _ARABIC_DIAC_OPT)
        else:
            pieces.append(re.escape(ch))
        idx += 1

    if not pieces:
        return re.compile(r"(?!)")

    body = "".join(pieces)
    # Apply word-boundary guards when phrase starts/ends with ASCII word characters
    starts_ascii_word = bool(re.match(r"^[A-Za-z0-9_]", cleaned))
    ends_ascii_word = bool(re.search(r"[A-Za-z0-9_]$", cleaned))
    prefix = r"(?<![A-Za-z0-9_])" if starts_ascii_word else ""
    suffix = r"(?![A-Za-z0-9_])" if ends_ascii_word else ""
    return re.compile(f"{prefix}{body}{suffix}", re.IGNORECASE)


def find_banned_phrases(
    text: str,
    banned_phrases: Optional[Sequence[str]],
) -> List[str]:
    """Return every banned phrase from Fact Vault found in `text` (case-insensitive, deduplicated)."""
    if not text or not banned_phrases:
        return []
    matched: List[str] = []
    seen_lower: set[str] = set()
    for raw in banned_phrases:
        phrase = str(raw or "").strip()
        if not phrase:
            continue
        key = phrase.lower()
        if key in seen_lower:
            continue
        if _phrase_pattern(phrase).search(text):
            seen_lower.add(key)
            matched.append(phrase)
    return matched


def parse_banned_phrases_text(raw_text: str) -> List[str]:
    """Parse comma/Arabic-comma/newline-separated banned phrases into a deduplicated list."""
    if not raw_text or not raw_text.strip():
        return []
    parts = re.split(r"[,،\n]+", raw_text)
    result: List[str] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = part.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            result.append(cleaned)
    return result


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


def detect_ai_slop(
    text: str,
    extra_phrases: Optional[Sequence[str]] = None,
) -> List[str]:
    """Detect Arabic & English AI-slop clichés present in `text`."""
    if not text:
        return []
    catalog: List[str] = list(AI_SLOP_PHRASES_AR) + list(AI_SLOP_PHRASES_EN)
    if extra_phrases:
        catalog.extend(extra_phrases)
    return find_banned_phrases(text, catalog)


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
        _MSA_RELATIVE_RE,
        DEFAULT_ANTI_BOT_PATTERNS,
        _compile_arabic_tolerant_pattern,
    )

    catalog: List[str] = list(AI_SLOP_PHRASES_AR) + list(AI_SLOP_PHRASES_EN)
    if extra_phrases:
        catalog.extend(extra_phrases)

    # Deduplicate exact phrases longest-first
    deduped: List[str] = []
    seen: set[str] = set()
    for item in catalog:
        cleaned = str(item or "").strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            deduped.append(cleaned)
    deduped.sort(key=len, reverse=True)

    # Collect non-overlapping spans with priority: bot-pattern > slop-mark > drift-mark
    spans: List[Tuple[int, int, str, str]] = []

    def _add_match(start: int, end: int, css_cls: str, tooltip: str) -> None:
        if end <= start:
            return
        for s_start, s_end, _, _ in spans:
            if not (end <= s_start or start >= s_end):
                return
        spans.append((start, end, css_cls, tooltip))

    # 1. Structural anti-bot patterns (pass empty list [] to disable, None uses defaults)
    bot_list = (
        list(anti_bot_patterns)
        if anti_bot_patterns is not None
        else list(DEFAULT_ANTI_BOT_PATTERNS)
    )
    for pat in bot_list:
        for m in _compile_arabic_tolerant_pattern(pat).finditer(text):
            _add_match(
                m.start(),
                m.end(),
                "bot-pattern-mark",
                "Anti-bot structural template — rewrite directly",
            )

    # 2. Classic AI-slop / banned phrases
    if deduped:
        sub_patterns = [_phrase_pattern(p).pattern for p in deduped]
        combined = re.compile("|".join(f"(?:{pat})" for pat in sub_patterns), re.IGNORECASE)
        for m in combined.finditer(text):
            _add_match(
                m.start(),
                m.end(),
                "slop-mark",
                "AI cliché — consider rewriting",
            )

    # 3. Formal-drift markers + repeated الذي/التي (only when active colloquial pack passes markers)
    if formal_drift_markers:
        for marker in formal_drift_markers:
            for m in _compile_arabic_tolerant_pattern(marker).finditer(text):
                _add_match(
                    m.start(),
                    m.end(),
                    "drift-mark",
                    "Formal MSA drift — consider warmer phrasing",
                )
        rel_matches = list(_MSA_RELATIVE_RE.finditer(text))
        if len(rel_matches) >= 2:
            for m in rel_matches:
                _add_match(
                    m.start(),
                    m.end(),
                    "drift-mark",
                    "Repeated formal relative pronoun — consider اللي",
                )

    # 4. Over-colloquial / hype markers (soft warning highlight)
    if over_colloquial_markers:
        for marker in over_colloquial_markers:
            for m in _compile_arabic_tolerant_pattern(marker).finditer(text):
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


def slugify_workspace_id(name: str) -> str:
    """Build a clean filesystem/SQLite-safe workspace ID from English or Arabic names."""
    raw = (name or "").strip()
    slug = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    if slug and slug != "default":
        return slug[:40]
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    return f"ws_{digest}"


def is_valid_tweet(
    tweet: str,
    max_length: int = TWEET_MAX_LENGTH,
    counts_urls_as_23: bool = True,
) -> bool:
    text = clean_tweet_text(tweet)
    if not text:
        return False
    if has_ai_preamble(text):
        return False
    return (
        tweet_effective_length(text, counts_urls_as_23=counts_urls_as_23) <= max_length
    )


def thread_tweet_max_length(
    reserve_numbering: bool = True,
    base_max_chars: int = TWEET_MAX_LENGTH,
) -> int:
    return (
        base_max_chars - THREAD_NUMBERING_RESERVE
        if reserve_numbering
        else base_max_chars
    )


def strip_leading_numbering(tweet: str) -> str:
    cleaned = clean_tweet_text(tweet)
    # Preserve genuine numbered lists (e.g. "1. First\n2. Second")
    if re.match(r"^\s*1[.)]\s", cleaned) and NUMBERED_LIST_LINE2_REGEX.search(cleaned):
        return cleaned
    return LEADING_NUM_REGEX.sub("", cleaned).strip()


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


def parse_style_examples_text(raw_text: str) -> List[str]:
    """Split pasted style examples strictly on explicit '---' lines so multi-paragraph posts stay intact."""
    if not raw_text or not raw_text.strip():
        return []
    blocks = re.split(r"(?:^|\n)\s*---\s*(?:\n|$)", raw_text.strip())
    return [b.strip() for b in blocks if b.strip()]


def format_thread_for_prompt(tweets: List[str], item_label: str = "Part") -> str:
    total = len(tweets)
    return "\n\n".join(
        f"[{item_label} {i + 1}/{total}]\n{t}" for i, t in enumerate(tweets)
    )


def format_thread_for_export(
    tweets: List[str],
    add_numbering: bool = True,
    item_label: str = "",
) -> str:
    total = len(tweets)
    formatted = []
    joined_all = "\n".join(tweets)
    arabic_content = is_rtl_text(joined_all)
    effective_label = item_label
    if arabic_content and item_label.strip().lower() == "slide":
        effective_label = "شريحة"

    for i, tweet in enumerate(tweets):
        text = clean_tweet_text(tweet)
        if add_numbering:
            tag = (
                f"{effective_label} {i + 1}/{total}".strip()
                if effective_label
                else f"{i + 1}/{total}"
            )
            formatted.append(f"{text}\n\n{tag}")
        else:
            formatted.append(text)
    return "\n\n---\n\n".join(formatted)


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
        if parts and not starts_with_nl and not parts[-1].endswith("\n"):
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
    return "".join(parts)


def build_settings_dict(
    selected_model: str,
    iterations: int,
    patience: int,
    use_cache: bool,
    evaluator_model: Optional[str] = None,
    adapter: str = DEFAULT_ADAPTER,
    use_parallel_angles: bool = DEFAULT_PARALLEL_ANGLES,
    enable_streaming: bool = DEFAULT_ENABLE_STREAMING,
    use_compiled_voice: bool = DEFAULT_USE_COMPILED_VOICE,
    platform_id: str = DEFAULT_PLATFORM_ID,
    active_platforms: Optional[List[str]] = None,
    persona_id: str = DEFAULT_PERSONA_ID,
    language: str = DEFAULT_LANGUAGE,
    free_models_only: bool = DEFAULT_FREE_MODELS_ONLY,
    arabic_dialect: str = DEFAULT_ARABIC_DIALECT,
    studio_mode: str = DEFAULT_STUDIO_MODE,
    optimization_strategy: str = DEFAULT_OPTIMIZATION_STRATEGY,
    active_workspace_id: str = DEFAULT_WORKSPACE_ID,
    voice_strategy: str = DEFAULT_VOICE_STRATEGY,
    register_pack_id: str = DEFAULT_REGISTER_PACK_ID,
    warmth_level: str = DEFAULT_WARMTH_LEVEL,
) -> Dict[str, Any]:
    return {
        "selected_model": selected_model,
        "evaluator_model": evaluator_model or selected_model,
        "iterations": iterations,
        "patience": patience,
        "use_cache": use_cache,
        "adapter": adapter,
        "use_parallel_angles": use_parallel_angles,
        "enable_streaming": enable_streaming,
        "use_compiled_voice": use_compiled_voice,
        "platform_id": platform_id,
        "active_platforms": active_platforms or list(DEFAULT_ACTIVE_PLATFORMS),
        "persona_id": persona_id,
        "language": language,
        "free_models_only": free_models_only,
        "arabic_dialect": arabic_dialect,
        "studio_mode": studio_mode,
        "optimization_strategy": optimization_strategy,
        "active_workspace_id": active_workspace_id,
        "voice_strategy": voice_strategy,
        "register_pack_id": register_pack_id,
        "warmth_level": warmth_level,
    }


def truncate_category_display(category: str, max_length: int = 30) -> str:
    if len(category) <= max_length:
        return category
    return category[:max_length] + "..."
