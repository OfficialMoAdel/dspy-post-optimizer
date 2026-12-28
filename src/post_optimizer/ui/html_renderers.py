"""Backwards-compatible UI re-export for HTML highlight and diff helpers (zero Streamlit import)."""

from post_optimizer.shared.html_renderers import (
    pack_highlight_kwargs,
    render_ai_slop_highlighted_html,
    render_word_diff_html,
)

__all__ = [
    "pack_highlight_kwargs",
    "render_ai_slop_highlighted_html",
    "render_word_diff_html",
]
