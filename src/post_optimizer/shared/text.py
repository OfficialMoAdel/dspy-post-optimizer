"""Pure leaf text predicates, length calculators, phrase matchers, and export formatters."""

import functools
import hashlib
import re
import unicodedata
from typing import List, Optional, Sequence

from post_optimizer.constants import (
    AI_PREAMBLE_PREFIXES,
    AI_SLOP_PHRASES_AR,
    AI_SLOP_PHRASES_EN,
    THREAD_NUMBERING_RESERVE,
    TWEET_MAX_LENGTH,
    TWITTER_URL_LENGTH,
)

URL_REGEX = re.compile(r"https?://[^\s<>\"'()]+|www\.[^\s<>\"'()]+", re.IGNORECASE)
URL_TRAILING_PUNCT = ".,!?;:]}"
LEADING_NUM_REGEX = re.compile(
    r"^\s*(?:\d+/\d+|\d+[.)]|Slide\s+\d+[:.)\-]?)\s*", re.IGNORECASE
)
NUMBERED_LIST_LINE2_REGEX = re.compile(r"\n\s*2[.)]\s")
ARABIC_CHAR_REGEX = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_ARABIC_DIACRITIC_CHAR_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ARABIC_LETTER_CHAR_RE = re.compile(r"[\u0621-\u064A]")
_ARABIC_DIAC_OPT = r"[\u064B-\u065F\u0670\u0640]*"


def is_free_model_id(model_id: str) -> bool:
    """Return True if an OpenRouter model ID refers to a free-tier model."""
    lower = (model_id or "").strip().lower()
    return lower == "openrouter/openrouter/free" or lower.endswith(":free")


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


def clean_tweet_text(tweet: str) -> str:
    text = (tweet or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        quote = text[0]
        inner = text[1:-1]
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


def has_ai_preamble(tweet: str) -> bool:
    lower = clean_tweet_text(tweet).lower()
    return any(lower.startswith(prefix) for prefix in AI_PREAMBLE_PREFIXES)


@functools.lru_cache(maxsize=512)
def phrase_pattern(phrase: str) -> re.Pattern[str]:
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
    starts_ascii_word = bool(re.match(r"^[A-Za-z0-9_]", cleaned))
    ends_ascii_word = bool(re.search(r"[A-Za-z0-9_]$", cleaned))
    prefix = r"(?<![A-Za-z0-9_])" if starts_ascii_word else ""
    suffix = r"(?![A-Za-z0-9_])" if ends_ascii_word else ""
    return re.compile(f"{prefix}{body}{suffix}", re.IGNORECASE)


_phrase_pattern = phrase_pattern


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
    if re.match(r"^\s*1[.)]\s", cleaned) and NUMBERED_LIST_LINE2_REGEX.search(cleaned):
        return cleaned
    return LEADING_NUM_REGEX.sub("", cleaned).strip()


def parse_style_examples_text(raw_text: str) -> List[str]:
    """Split pasted style examples strictly on explicit '---' lines so multi-paragraph posts stay intact."""
    if not raw_text or not raw_text.strip():
        return []
    blocks = re.split(r"(?:^|\n)\s*---\s*(?:\n|$)", raw_text.strip())
    return [b.strip() for b in blocks if b.strip()]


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


def truncate_category_display(category: str, max_length: int = 30) -> str:
    if len(category) <= max_length:
        return category
    return category[:max_length] + "..."
