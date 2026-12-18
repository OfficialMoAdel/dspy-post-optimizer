"""
Backwards-compatible pure Python facade (ZERO Streamlit imports).
Delegates persistence to `storage.py`, LM/adapter creation to `lm_factory.py`,
and OpenRouter catalog/pricing to `openrouter.py`.
"""

from typing import Any, Dict, List, Optional

import dspy

from post_optimizer.constants import (
    CATEGORIES_FILE,
    DEFAULT_ADAPTER,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_MODEL,
    DEFAULT_USE_CACHE,
    GENERATOR_BASE_TEMPERATURE,
    HISTORY_FILE,
    OPTIMIZATION_HISTORY_FILE,
    PLATFORM_CATEGORIES_FILE,
    SETTINGS_FILE,
    THREAD_CATEGORIES_FILE,
)
from post_optimizer.helpers import is_valid_tweet, tweet_effective_length
from post_optimizer.lm_factory import (
    configure_dspy_cache,
    create_evaluator_lm,
    create_isolated_lm,
    get_available_adapters,
    get_dspy_adapter,
    get_openrouter_api_key,
)
from post_optimizer.models import CategoryConfig, OptimizationRecord
from post_optimizer.openrouter import (
    estimate_usage_cost,
    fetch_openrouter_catalog,
    fetch_openrouter_models,
    is_free_model_id,
)
from post_optimizer.platforms import get_platform_profile
from post_optimizer.storage import (
    StorageError,
    add_optimization_record,
    add_to_input_history,
    atomic_write_json,
    get_default_settings,
)
from post_optimizer.storage import (
    load_all_platform_categories as _load_all_platform_categories,
)
from post_optimizer.storage import (
    load_input_history as _load_input_history,
)
from post_optimizer.storage import (
    load_optimization_history as _load_optimization_history,
)
from post_optimizer.storage import (
    load_settings as _load_settings,
)
from post_optimizer.storage import (
    save_all_platform_categories as _save_all_platform_categories,
)
from post_optimizer.storage import (
    save_input_history as _save_input_history,
)
from post_optimizer.storage import (
    save_optimization_history as _save_optimization_history,
)
from post_optimizer.storage import (
    save_settings as _save_settings,
)

# Backwards-compatible alias for tests/callers
_atomic_write_json = atomic_write_json


def get_dspy_lm(
    model_name: str,
    temperature: float = GENERATOR_BASE_TEMPERATURE,
    use_cache: bool = DEFAULT_USE_CACHE,
    rollout_id: Optional[int] = None,
) -> dspy.LM:
    return create_isolated_lm(
        model_name=model_name,
        temperature=temperature,
        use_cache=use_cache,
        rollout_id=rollout_id,
    )


def get_evaluator_lm(
    model_name: str = DEFAULT_EVALUATOR_MODEL,
    use_cache: bool = DEFAULT_USE_CACHE,
) -> dspy.LM:
    return create_evaluator_lm(model_name=model_name, use_cache=use_cache)


def initialize_dspy(
    model_name: str = DEFAULT_MODEL,
    use_cache: bool = DEFAULT_USE_CACHE,
    adapter_key: str = DEFAULT_ADAPTER,
) -> bool:
    """
    Validate API key availability and configure DSPy cache without mutating
    thread-bound global dspy.settings (all calls use explicit dspy.context).
    """
    _ = model_name, adapter_key
    get_openrouter_api_key()
    configure_dspy_cache(use_cache=use_cache)
    return True


def load_all_platform_categories() -> Dict[str, List[CategoryConfig]]:
    return _load_all_platform_categories(
        platform_categories_file=PLATFORM_CATEGORIES_FILE,
        legacy_single_file=CATEGORIES_FILE,
        legacy_thread_file=THREAD_CATEGORIES_FILE,
    )


def save_all_platform_categories(
    platform_categories: Dict[str, List[CategoryConfig]],
) -> None:
    _save_all_platform_categories(
        platform_categories,
        platform_categories_file=PLATFORM_CATEGORIES_FILE,
    )


def save_settings(settings: Dict[str, Any]) -> None:
    _save_settings(settings, settings_file=SETTINGS_FILE)


def load_settings() -> Dict[str, Any]:
    return _load_settings(settings_file=SETTINGS_FILE)


def save_input_history(history: List[str]) -> None:
    _save_input_history(history, history_file=HISTORY_FILE)


def load_input_history() -> List[str]:
    return _load_input_history(history_file=HISTORY_FILE)


def load_optimization_history() -> List[OptimizationRecord]:
    return _load_optimization_history(
        optimization_history_file=OPTIMIZATION_HISTORY_FILE
    )


def save_optimization_history(records: List[OptimizationRecord]) -> None:
    _save_optimization_history(
        records, optimization_history_file=OPTIMIZATION_HISTORY_FILE
    )


__all__ = [
    "StorageError",
    "atomic_write_json",
    "estimate_usage_cost",
    "get_available_adapters",
    "is_free_model_id",
    "get_dspy_adapter",
    "fetch_openrouter_catalog",
    "fetch_openrouter_models",
    "get_dspy_lm",
    "get_evaluator_lm",
    "initialize_dspy",
    "load_all_platform_categories",
    "save_all_platform_categories",
    "save_settings",
    "load_settings",
    "get_default_settings",
    "save_input_history",
    "load_input_history",
    "add_to_input_history",
    "load_optimization_history",
    "save_optimization_history",
    "add_optimization_record",
    "is_valid_tweet",
    "tweet_effective_length",
    "get_platform_profile",
]
