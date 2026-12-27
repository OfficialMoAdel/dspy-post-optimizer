"""
Backwards-compatible OpenRouter catalog and pricing facade (zero Streamlit dependency).
Delegates to `post_optimizer.clients.openrouter_client` and `post_optimizer.shared.text`.
"""

from post_optimizer.clients.openrouter_client import (
    check_openrouter_reachability,
    estimate_usage_cost,
    fetch_openrouter_catalog,
    fetch_openrouter_models,
)
from post_optimizer.shared.text import is_free_model_id

__all__ = [
    "check_openrouter_reachability",
    "estimate_usage_cost",
    "fetch_openrouter_catalog",
    "fetch_openrouter_models",
    "is_free_model_id",
]
