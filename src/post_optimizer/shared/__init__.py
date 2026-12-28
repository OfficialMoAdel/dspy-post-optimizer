"""Dependency-free leaf utilities shared across all layers (zero Streamlit / DSPy / I/O imports)."""

from typing import Any, List

from post_optimizer.shared.rubrics import (
    normalize_categories,
    platform_effective_length,
)
from post_optimizer.shared.text import (
    clean_tweet_text,
    detect_ai_slop,
    find_banned_phrases,
    format_thread_for_export,
    has_ai_preamble,
    is_free_model_id,
    is_rtl_text,
    is_valid_tweet,
    parse_banned_phrases_text,
    parse_style_examples_text,
    phrase_pattern,
    slugify_workspace_id,
    strip_leading_numbering,
    thread_tweet_max_length,
    truncate_category_display,
    tweet_effective_length,
)

__all__ = [
    "build_settings_dict",
    "clean_tweet_text",
    "detect_ai_slop",
    "find_banned_phrases",
    "format_thread_for_export",
    "get_default_settings",
    "has_ai_preamble",
    "is_free_model_id",
    "is_rtl_text",
    "is_valid_tweet",
    "normalize_categories",
    "normalize_settings",
    "parse_banned_phrases_text",
    "parse_style_examples_text",
    "phrase_pattern",
    "platform_effective_length",
    "slugify_workspace_id",
    "strip_leading_numbering",
    "thread_tweet_max_length",
    "truncate_category_display",
    "tweet_effective_length",
]


def __getattr__(name: str) -> Any:
    if name in ("build_settings_dict", "get_default_settings", "normalize_settings"):
        from post_optimizer.shared import settings

        return getattr(settings, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
