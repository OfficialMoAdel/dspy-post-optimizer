"""
Helper utilities for text validation, LM history token tracking, category normalization, diffing, and formatting.
"""

import difflib
import html
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from constants import (
    AI_PREAMBLE_PREFIXES,
    DEFAULT_ADAPTER,
    DEFAULT_ENABLE_STREAMING,
    DEFAULT_PARALLEL_ANGLES,
    DEFAULT_USE_COMPILED_VOICE,
    MAX_SCORE,
    THREAD_NUMBERING_RESERVE,
    TWEET_MAX_LENGTH,
    TWITTER_URL_LENGTH,
)
from models import CategoryConfig, EvaluationResult, FailedAttempt, TokenUsage

URL_REGEX = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
LEADING_NUM_REGEX = re.compile(r"^\s*(?:\d+/\d+|\d+[.)])\s*")


def _get_dspy_global_history() -> Optional[List[Any]]:
    """Access DSPy's GLOBAL_HISTORY list (captures calls even from lm.copy() inside Refine/Parallel)."""
    try:
        from dspy.clients.base_lm import GLOBAL_HISTORY
        if isinstance(GLOBAL_HISTORY, list):
            return GLOBAL_HISTORY
    except Exception:
        pass
    return None


def _parse_usage_obj(raw_usage: Any) -> Tuple[int, int, int]:
    """Extract (prompt_tokens, completion_tokens, total_tokens) from dict or Pydantic/OpenAI usage object."""
    if raw_usage is None:
        return 0, 0, 0
    if isinstance(raw_usage, dict):
        p = int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0)
        c = int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0)
        t = int(raw_usage.get("total_tokens") or (p + c))
        return p, c, t
    p = int(getattr(raw_usage, "prompt_tokens", None) or getattr(raw_usage, "input_tokens", None) or 0)
    c = int(getattr(raw_usage, "completion_tokens", None) or getattr(raw_usage, "output_tokens", None) or 0)
    t = int(getattr(raw_usage, "total_tokens", None) or (p + c))
    return p, c, t


def _usage_from_history_entries(entries: Sequence[Any]) -> TokenUsage:
    """Aggregate real token usage and cache hits from DSPy LM history entries."""
    prompt_t = 0
    comp_t = 0
    total_t = 0
    calls = 0
    cached_calls = 0

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        usage_raw = entry.get("usage")
        if not usage_raw:
            # Check nested response.usage if present
            resp = entry.get("response")
            if isinstance(resp, dict):
                usage_raw = resp.get("usage")
            elif resp is not None:
                usage_raw = getattr(resp, "usage", None)

        p, c, t = _parse_usage_obj(usage_raw)
        if t > 0:
            prompt_t += p
            comp_t += c
            total_t += t
            calls += 1
        else:
            # Cache hits in DSPy/LiteLLM record empty usage dict
            cached_calls += 1

    return TokenUsage(
        prompt_tokens=prompt_t,
        completion_tokens=comp_t,
        total_tokens=total_t,
        calls=calls,
        cached_calls=cached_calls,
    )


def snapshot_lm_history(*lms: Any) -> Tuple[int, Dict[int, int]]:
    """Capture current length of GLOBAL_HISTORY and individual LM histories before a step."""
    gh = _get_dspy_global_history()
    gh_len = len(gh) if gh is not None else -1
    per_lm: Dict[int, int] = {}
    for lm in lms:
        if lm is not None and hasattr(lm, "history") and isinstance(lm.history, list):
            per_lm[id(lm)] = len(lm.history)
    return gh_len, per_lm


def collect_lm_history_usage(
    snapshot: Tuple[int, Dict[int, int]],
    *lms: Any,
    fallback_usage: Optional[TokenUsage] = None,
) -> TokenUsage:
    """
    Compute exact token delta since `snapshot`.
    Prefers DSPy GLOBAL_HISTORY (catches Refine/Parallel/lm.copy calls),
    falls back to per-LM `.history`, then `fallback_usage`.
    """
    gh_start, per_lm_start = snapshot
    gh = _get_dspy_global_history()
    if gh is not None and gh_start >= 0 and len(gh) > gh_start:
        new_entries = gh[gh_start:]
        usage = _usage_from_history_entries(new_entries)
        if usage.total_tokens > 0 or usage.cached_calls > 0:
            return usage

    combined = TokenUsage()
    for lm in lms:
        if lm is not None and hasattr(lm, "history") and isinstance(lm.history, list):
            start_idx = per_lm_start.get(id(lm), 0)
            if len(lm.history) > start_idx:
                combined = combined + _usage_from_history_entries(lm.history[start_idx:])

    if combined.total_tokens > 0 or combined.cached_calls > 0:
        return combined
    return fallback_usage or TokenUsage()


def extract_prediction_usage(pred: Any) -> TokenUsage:
    """Safely extract prompt/completion/total token counts from a DSPy Prediction."""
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
    categories: Sequence[Union[CategoryConfig, Dict[str, Any], str]]
) -> List[CategoryConfig]:
    """Accept legacy List[str], dicts, or CategoryConfig objects and return CategoryConfig list."""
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
                normalized.append(CategoryConfig(name=name.strip(), description=desc.strip()))
            else:
                normalized.append(CategoryConfig(name=raw, description=""))
    return normalized


def clean_tweet_text(tweet: str) -> str:
    """Strip surrounding whitespace and accidental wrapping quotes."""
    text = (tweet or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    return text


def tweet_effective_length(tweet: str) -> int:
    """Calculate X/Twitter character length (every URL counts as 23 chars)."""
    text = clean_tweet_text(tweet)
    urls = URL_REGEX.findall(text)
    if not urls:
        return len(text)
    without_urls = URL_REGEX.sub("", text)
    return len(without_urls) + len(urls) * TWITTER_URL_LENGTH


def has_ai_preamble(tweet: str) -> bool:
    """Detect chatty LLM preambles like 'Here is your tweet:'."""
    lower = clean_tweet_text(tweet).lower()
    return any(lower.startswith(prefix) for prefix in AI_PREAMBLE_PREFIXES)


def is_valid_tweet(tweet: str, max_length: int = TWEET_MAX_LENGTH) -> bool:
    """Check non-empty, within X character limit, and free of AI preamble."""
    text = clean_tweet_text(tweet)
    if not text:
        return False
    if has_ai_preamble(text):
        return False
    return tweet_effective_length(text) <= max_length


def thread_tweet_max_length(reserve_numbering: bool = True) -> int:
    """Effective character budget per tweet inside a thread."""
    return TWEET_MAX_LENGTH - THREAD_NUMBERING_RESERVE if reserve_numbering else TWEET_MAX_LENGTH


def strip_leading_numbering(tweet: str) -> str:
    """Remove accidental '1/5 ' or '1. ' prefixes so numbering stays consistent."""
    return LEADING_NUM_REGEX.sub("", clean_tweet_text(tweet)).strip()


def format_categories_for_prompt(categories: List[CategoryConfig]) -> List[str]:
    """Format categories as a clean numbered list (never comma-joined)."""
    return [f"{i + 1}. {cat.formatted_label()}" for i, cat in enumerate(categories)]


def format_evaluation_for_generator(evaluation: Optional[EvaluationResult]) -> str:
    """Format category-by-category reasoning and weighted score for the generator."""
    if not evaluation or not evaluation.evaluations:
        return ""
    lines = [f"Overall Weighted Score: {evaluation.weighted_score():.2f}/{MAX_SCORE}"]
    for ev in evaluation.evaluations:
        lines.append(f"- {ev.category} ({ev.score}/{MAX_SCORE}): {ev.reasoning}")
    return "\n".join(lines)


def format_failed_attempts(failed_attempts: List[FailedAttempt]) -> str:
    """Summarize rejected attempts so the generator explores a new angle."""
    if not failed_attempts:
        return "None yet."
    lines = []
    for attempt in failed_attempts:
        lines.append(
            f"- Attempt #{attempt.iteration} (Score {attempt.score:.2f}): "
            f"\"{attempt.content_preview}\" -> Why it failed: {attempt.key_critique}"
        )
    return "\n".join(lines)


def extract_weakest_critique(evaluation: EvaluationResult) -> str:
    """Pull the lowest-scoring category's reasoning as a concise critique."""
    weakest = min(evaluation.evaluations, key=lambda ev: ev.score)
    return f"{weakest.category} ({weakest.score}/{MAX_SCORE}): {weakest.reasoning}"


def format_style_examples(style_examples: Optional[List[str]]) -> str:
    """Format optional user-provided voice/style examples."""
    if not style_examples:
        return "No style examples provided; write in a clear, direct, human voice."
    cleaned = [ex.strip() for ex in style_examples if ex and ex.strip()]
    if not cleaned:
        return "No style examples provided; write in a clear, direct, human voice."
    return "\n---\n".join(cleaned)


def parse_style_examples_text(raw_text: str) -> List[str]:
    """Split user-pasted style examples separated by blank lines or '---'."""
    if not raw_text or not raw_text.strip():
        return []
    blocks = re.split(r"\n\s*---\s*\n|\n\s*\n", raw_text.strip())
    return [b.strip() for b in blocks if b.strip()]


def format_thread_for_prompt(tweets: List[str]) -> str:
    """Format a thread with clear [1/N] headers for the evaluator."""
    total = len(tweets)
    return "\n\n".join(f"[{i + 1}/{total}]\n{t}" for i, t in enumerate(tweets))


def format_thread_for_export(tweets: List[str], add_numbering: bool = True) -> str:
    """Format final thread ready to copy & paste into X."""
    total = len(tweets)
    formatted = []
    for i, tweet in enumerate(tweets):
        text = clean_tweet_text(tweet)
        if add_numbering:
            formatted.append(f"{text}\n\n{i + 1}/{total}")
        else:
            formatted.append(text)
    return "\n\n---\n\n".join(formatted)


def render_word_diff_html(original: str, optimized: str) -> str:
    """Build an inline HTML word-level diff between original draft and optimized tweet."""
    orig_words = original.split()
    opt_words = optimized.split()
    matcher = difflib.SequenceMatcher(None, orig_words, opt_words)
    parts: List[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(html.escape(" ".join(orig_words[i1:i2])))
        elif tag == "delete":
            removed = html.escape(" ".join(orig_words[i1:i2]))
            parts.append(f'<span class="diff-del">{removed}</span>')
        elif tag == "insert":
            added = html.escape(" ".join(opt_words[j1:j2]))
            parts.append(f'<span class="diff-add">{added}</span>')
        elif tag == "replace":
            removed = html.escape(" ".join(orig_words[i1:i2]))
            added = html.escape(" ".join(opt_words[j1:j2]))
            parts.append(f'<span class="diff-del">{removed}</span> <span class="diff-add">{added}</span>')
    return " ".join(parts)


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
    }


def truncate_category_display(category: str, max_length: int = 30) -> str:
    if len(category) <= max_length:
        return category
    return category[:max_length] + "..."
