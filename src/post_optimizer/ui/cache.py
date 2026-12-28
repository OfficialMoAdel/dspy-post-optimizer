"""
Streamlit-only caching layer wrapping pure Python openrouter & lm_factory modules.
Keeps `@st.cache_resource` and `@st.cache_data` strictly inside `ui/`.
"""

import os
from typing import Dict, Optional, Tuple

import dspy
import streamlit as st

from post_optimizer.clients.openrouter_client import fetch_openrouter_catalog
from post_optimizer.constants import (
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_USE_CACHE,
    DEFAULT_WORKSPACE_ID,
    EVALUATOR_TEMPERATURE,
    GENERATOR_BASE_TEMPERATURE,
)
from post_optimizer.lm_factory import (
    create_base_dspy_lm,
    create_isolated_lm,
    get_api_key_fingerprint,
)
from post_optimizer.models import CompiledProfileInfo, ModelPricing
from post_optimizer.services.voice import get_profile_info, get_profile_path


@st.cache_resource
def _cached_base_lm(
    model_name: str,
    temperature: float,
    use_cache: bool,
    api_key_fingerprint: str,
) -> dspy.LM:
    _ = api_key_fingerprint
    return create_base_dspy_lm(
        model_name=model_name,
        temperature=temperature,
        use_cache=use_cache,
    )


def get_cached_dspy_lm(
    model_name: str,
    temperature: float = GENERATOR_BASE_TEMPERATURE,
    use_cache: bool = DEFAULT_USE_CACHE,
    rollout_id: Optional[int] = None,
) -> dspy.LM:
    """Return a fresh isolated LM `.copy()` backed by a cached base client."""
    fingerprint = get_api_key_fingerprint()
    base = _cached_base_lm(
        model_name=model_name,
        temperature=round(temperature, 2),
        use_cache=use_cache,
        api_key_fingerprint=fingerprint,
    )
    return create_isolated_lm(
        model_name=model_name,
        temperature=temperature,
        use_cache=use_cache,
        rollout_id=rollout_id,
        base_lm=base,
    )


def get_cached_evaluator_lm(
    model_name: str = DEFAULT_EVALUATOR_MODEL,
    use_cache: bool = DEFAULT_USE_CACHE,
) -> dspy.LM:
    return get_cached_dspy_lm(
        model_name=model_name,
        temperature=EVALUATOR_TEMPERATURE,
        use_cache=use_cache,
        rollout_id=None,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def cached_openrouter_catalog(
    free_only: bool = False,
) -> Tuple[Dict[str, str], Dict[str, ModelPricing]]:
    """Cached OpenRouter model catalog + USD pricing map."""
    return fetch_openrouter_catalog(free_only=free_only)


@st.cache_data(show_spinner=False)
def _load_profile_info_cached(
    platform_id: str,
    workspace_id: str,
    profile_path: str,
    mtime_ns: int,
) -> CompiledProfileInfo:
    _ = profile_path, mtime_ns
    return get_profile_info(platform_id, workspace_id=workspace_id)


def cached_get_profile_info(
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> CompiledProfileInfo:
    """Avoid re-reading GEPA profile JSON from disk on every rerun unless mtime changed."""
    path = get_profile_path(platform_id, workspace_id=workspace_id)
    try:
        mtime_ns = os.stat(path).st_mtime_ns
    except OSError:
        mtime_ns = -1
    return _load_profile_info_cached(platform_id, workspace_id, path, mtime_ns)
