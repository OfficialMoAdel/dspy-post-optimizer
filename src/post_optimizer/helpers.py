"""
Backwards-compatible helpers facade (zero Streamlit dependency).
Delegates to layer-appropriate modules:
- `shared.text` (pure leaf text utilities)
- `shared.rubrics` (rubric normalization & platform-aware length)
- `shared.settings` (`build_settings_dict`)
- `core.telemetry` (isolated per-LM token & USD usage tracking)
- `core.prompt_formatting` (DSPy prompt formatting)
- `ui.html_renderers` (HTML diff & AI-slop highlighting)
"""

from post_optimizer.core.prompt_formatting import (
    extract_weakest_critique,
    format_categories_for_prompt,
    format_evaluation_for_generator,
    format_fact_vault_for_prompt,
    format_failed_attempts,
    format_style_examples,
    format_thread_for_prompt,
)
from post_optimizer.core.telemetry import (
    _entry_cost_usd,
    _is_entry_cache_hit,
    _parse_usage_obj,
    _usage_from_history_entries,
    collect_lm_history_usage,
    extract_prediction_usage,
    snapshot_lm_history,
)
from post_optimizer.shared.rubrics import (
    normalize_categories,
    platform_effective_length,
)
from post_optimizer.shared.settings import build_settings_dict
from post_optimizer.shared.text import (
    ARABIC_CHAR_REGEX,
    LEADING_NUM_REGEX,
    NUMBERED_LIST_LINE2_REGEX,
    URL_REGEX,
    URL_TRAILING_PUNCT,
    _phrase_pattern,
    _x_weighted_char_length,
    clean_tweet_text,
    detect_ai_slop,
    find_banned_phrases,
    format_thread_for_export,
    has_ai_preamble,
    is_rtl_text,
    is_valid_tweet,
    parse_banned_phrases_text,
    parse_style_examples_text,
    slugify_workspace_id,
    strip_leading_numbering,
    thread_tweet_max_length,
    truncate_category_display,
    tweet_effective_length,
)
from post_optimizer.ui.html_renderers import (
    render_ai_slop_highlighted_html,
    render_word_diff_html,
)

__all__ = [
    "ARABIC_CHAR_REGEX",
    "LEADING_NUM_REGEX",
    "NUMBERED_LIST_LINE2_REGEX",
    "URL_REGEX",
    "URL_TRAILING_PUNCT",
    "_entry_cost_usd",
    "_is_entry_cache_hit",
    "_parse_usage_obj",
    "_phrase_pattern",
    "_usage_from_history_entries",
    "_x_weighted_char_length",
    "build_settings_dict",
    "clean_tweet_text",
    "collect_lm_history_usage",
    "detect_ai_slop",
    "extract_prediction_usage",
    "extract_weakest_critique",
    "find_banned_phrases",
    "format_categories_for_prompt",
    "format_evaluation_for_generator",
    "format_fact_vault_for_prompt",
    "format_failed_attempts",
    "format_style_examples",
    "format_thread_for_export",
    "format_thread_for_prompt",
    "has_ai_preamble",
    "is_rtl_text",
    "is_valid_tweet",
    "normalize_categories",
    "parse_banned_phrases_text",
    "parse_style_examples_text",
    "platform_effective_length",
    "render_ai_slop_highlighted_html",
    "render_word_diff_html",
    "slugify_workspace_id",
    "snapshot_lm_history",
    "strip_leading_numbering",
    "thread_tweet_max_length",
    "truncate_category_display",
    "tweet_effective_length",
]
