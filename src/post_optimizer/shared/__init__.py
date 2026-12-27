"""Dependency-free leaf utilities shared across all layers (zero Streamlit / DSPy / I/O imports)."""

from post_optimizer.shared.settings import (
    build_settings_dict,
    get_default_settings,
    normalize_settings,
)
from post_optimizer.shared.text import is_free_model_id

__all__ = [
    "build_settings_dict",
    "get_default_settings",
    "is_free_model_id",
    "normalize_settings",
]
