"""
Pure Python DSPy 3.5 adapter and isolated LM factory (zero Streamlit dependency).
- Never mutates global dspy.settings per request (prevents cross-thread RuntimeError)
- Always returns isolated BaseLM.copy() instances so `.history` never leaks across runs/sessions
- Supports live .env reloads for OPENROUTER_API_KEY without process restarts
"""

import hashlib
import os
from typing import Any, Dict, Optional

import dspy
from dotenv import dotenv_values

from post_optimizer.config.env import ensure_env_loaded
from post_optimizer.constants import (
    AVAILABLE_ADAPTERS,
    DEFAULT_ADAPTER,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_USE_CACHE,
    ENV_FILE,
    ERROR_NO_API_KEY,
    EVALUATOR_TEMPERATURE,
    GENERATOR_BASE_TEMPERATURE,
    OPENROUTER_API_BASE,
    OPENROUTER_MAX_TOKENS,
)

_ADAPTER_ATTR_MAP: Dict[str, str] = {
    "xml": "XMLAdapter",
    "json": "JSONAdapter",
    "chat": "ChatAdapter",
}


def get_openrouter_api_key() -> str:
    """Read OPENROUTER_API_KEY with process environment taking priority over .env (live reload)."""
    ensure_env_loaded(ENV_FILE)
    env_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if env_key:
        return env_key
    env_vals = dotenv_values(ENV_FILE) if ENV_FILE.exists() else {}
    file_key = (env_vals.get("OPENROUTER_API_KEY") or "").strip()
    if not file_key:
        raise ValueError(ERROR_NO_API_KEY)
    return file_key


def fingerprint_api_key(api_key: Optional[str]) -> str:
    """Compute a short non-reversible SHA-256 fingerprint for an API key (or 'missing')."""
    clean = (api_key or "").strip()
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12] if clean else "missing"


def get_api_key_fingerprint() -> str:
    """Short hash of the active API key for safe cache invalidation without exposing secrets."""
    try:
        key = get_openrouter_api_key()
    except ValueError:
        return "missing"
    return fingerprint_api_key(key)


def get_available_adapters() -> Dict[str, str]:
    """Return only DSPy adapters actually exported by the installed dspy package."""
    available = {
        label: key
        for label, key in AVAILABLE_ADAPTERS.items()
        if key in _ADAPTER_ATTR_MAP and hasattr(dspy, _ADAPTER_ATTR_MAP[key])
    }
    if not available:
        return {"ChatAdapter (Legacy Markers)": "chat"}
    return available


def get_dspy_adapter(adapter_key: str = DEFAULT_ADAPTER) -> Any:
    key = (adapter_key or DEFAULT_ADAPTER).lower().strip()
    attr = _ADAPTER_ATTR_MAP.get(key)
    if attr and hasattr(dspy, attr):
        return getattr(dspy, attr)()
    if hasattr(dspy, "XMLAdapter"):
        return dspy.XMLAdapter()
    return dspy.ChatAdapter()


def configure_dspy_cache(use_cache: bool = DEFAULT_USE_CACHE) -> None:
    """Safely configure DSPy cache toggles without touching thread-bound dspy.settings."""
    try:
        dspy.configure_cache(
            enable_memory_cache=use_cache,
            enable_disk_cache=use_cache,
        )
    except Exception:
        pass


def create_base_dspy_lm(
    model_name: str,
    temperature: float = GENERATOR_BASE_TEMPERATURE,
    use_cache: bool = DEFAULT_USE_CACHE,
    api_key: Optional[str] = None,
) -> dspy.LM:
    """Create a fresh base dspy.LM instance configured for OpenRouter."""
    ensure_env_loaded(ENV_FILE)
    key = api_key or get_openrouter_api_key()
    return dspy.LM(
        model=model_name,
        api_key=key,
        api_base=OPENROUTER_API_BASE,
        max_tokens=OPENROUTER_MAX_TOKENS,
        temperature=round(temperature, 2),
        cache=use_cache,
    )


def create_isolated_lm(
    model_name: str,
    temperature: float = GENERATOR_BASE_TEMPERATURE,
    use_cache: bool = DEFAULT_USE_CACHE,
    rollout_id: Optional[int] = None,
    base_lm: Optional[dspy.LM] = None,
) -> dspy.LM:
    """
    Return an isolated dspy.LM copy with a fresh empty `.history` list so token accounting
    never leaks across concurrent tabs, runs, or sessions.
    """
    try:
        source = base_lm or create_base_dspy_lm(
            model_name=model_name,
            temperature=round(temperature, 2),
            use_cache=use_cache,
        )
        copy_kwargs: Dict[str, Any] = {
            "temperature": round(temperature, 2),
            "cache": use_cache,
        }
        if rollout_id is not None and temperature > 0:
            copy_kwargs["rollout_id"] = rollout_id
        return source.copy(**copy_kwargs)
    except Exception as e:
        raise RuntimeError(f"Failed to create LM ({model_name}): {str(e)}") from e


def create_evaluator_lm(
    model_name: str = DEFAULT_EVALUATOR_MODEL,
    use_cache: bool = DEFAULT_USE_CACHE,
    base_lm: Optional[dspy.LM] = None,
) -> dspy.LM:
    return create_isolated_lm(
        model_name=model_name,
        temperature=EVALUATOR_TEMPERATURE,
        use_cache=use_cache,
        rollout_id=None,
        base_lm=base_lm,
    )
