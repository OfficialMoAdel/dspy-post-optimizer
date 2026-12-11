"""
File I/O, OpenRouter catalog fetching, DSPy 3.5 adapter/LM management, and history persistence.
"""

import json
import os
from dotenv import load_dotenv

load_dotenv()

from typing import Any, Dict, List, Optional
import dspy
import streamlit as st
from constants import (
    AVAILABLE_MODELS,
    CATEGORIES_FILE,
    DEFAULT_ADAPTER,
    DEFAULT_CATEGORIES,
    DEFAULT_ENABLE_STREAMING,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_ITERATIONS,
    DEFAULT_MODEL,
    DEFAULT_PARALLEL_ANGLES,
    DEFAULT_PATIENCE,
    DEFAULT_THREAD_CATEGORIES,
    DEFAULT_USE_CACHE,
    DEFAULT_USE_COMPILED_VOICE,
    ERROR_DSPy_INIT,
    ERROR_LOAD_CATEGORIES,
    ERROR_LOAD_HISTORY,
    ERROR_LOAD_SETTINGS,
    ERROR_NO_API_KEY,
    ERROR_SAVE_CATEGORIES,
    ERROR_SAVE_HISTORY,
    ERROR_SAVE_SETTINGS,
    EVALUATOR_TEMPERATURE,
    GENERATOR_BASE_TEMPERATURE,
    HISTORY_FILE,
    MAX_HISTORY_ITEMS,
    MAX_OPTIMIZATION_HISTORY_ITEMS,
    OPENROUTER_API_BASE,
    OPENROUTER_MAX_TOKENS,
    OPTIMIZATION_HISTORY_FILE,
    SETTINGS_FILE,
    THREAD_CATEGORIES_FILE,
)
from helpers import is_valid_tweet, normalize_categories, tweet_effective_length
from models import CategoryConfig, OptimizationRecord


def get_dspy_adapter(adapter_key: str = DEFAULT_ADAPTER) -> Any:
    """Instantiate the selected DSPy 3.5 Adapter with graceful fallback."""
    key = (adapter_key or DEFAULT_ADAPTER).lower().strip()
    if key == "xml" and hasattr(dspy, "XMLAdapter"):
        return dspy.XMLAdapter()
    if key == "baml" and hasattr(dspy, "BAMLAdapter"):
        return dspy.BAMLAdapter()
    if key == "json" and hasattr(dspy, "JSONAdapter"):
        return dspy.JSONAdapter()
    if key == "chat" and hasattr(dspy, "ChatAdapter"):
        return dspy.ChatAdapter()
    if hasattr(dspy, "XMLAdapter"):
        return dspy.XMLAdapter()
    return dspy.ChatAdapter()


@st.cache_resource
def _get_base_dspy_lm(model_name: str, temperature: float, use_cache: bool) -> dspy.LM:
    """Create a cached base DSPy LM instance for a (model, temperature, cache) tuple."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_key:
        raise ValueError(ERROR_NO_API_KEY)

    return dspy.LM(
        model=model_name,
        api_key=openrouter_key,
        api_base=OPENROUTER_API_BASE,
        max_tokens=OPENROUTER_MAX_TOKENS,
        temperature=temperature,
        cache=use_cache,
    )


def get_dspy_lm(
    model_name: str,
    temperature: float = GENERATOR_BASE_TEMPERATURE,
    use_cache: bool = DEFAULT_USE_CACHE,
    rollout_id: Optional[int] = None,
) -> dspy.LM:
    """Return a DSPy LM instance with optional rollout_id cache bypass."""
    try:
        base_lm = _get_base_dspy_lm(model_name, round(temperature, 2), use_cache)
        if rollout_id is not None and temperature > 0:
            return base_lm.copy(rollout_id=rollout_id, temperature=round(temperature, 2))
        return base_lm
    except Exception as e:
        raise RuntimeError(f"Failed to create LM ({model_name}): {str(e)}") from e


def get_evaluator_lm(
    model_name: str = DEFAULT_EVALUATOR_MODEL,
    use_cache: bool = DEFAULT_USE_CACHE,
) -> dspy.LM:
    """Deterministic LM (temperature=0.0) dedicated to scoring and critique."""
    return get_dspy_lm(
        model_name=model_name,
        temperature=EVALUATOR_TEMPERATURE,
        use_cache=use_cache,
        rollout_id=None,
    )


def initialize_dspy(
    model_name: str = DEFAULT_MODEL,
    use_cache: bool = DEFAULT_USE_CACHE,
    adapter_key: str = DEFAULT_ADAPTER,
) -> bool:
    """Configure DSPy global cache, token usage tracking, adapter, and default LM."""
    try:
        dspy.configure_cache(
            enable_memory_cache=use_cache,
            enable_disk_cache=use_cache,
        )
    except Exception:
        pass

    adapter = get_dspy_adapter(adapter_key)
    if not hasattr(dspy, "_optimizer_configured"):
        try:
            default_lm = get_dspy_lm(model_name, GENERATOR_BASE_TEMPERATURE, use_cache)
            dspy.configure(lm=default_lm, adapter=adapter, track_usage=True)
            dspy._optimizer_configured = True  # type: ignore[attr-defined]
        except Exception as e:
            raise RuntimeError(f"{ERROR_DSPy_INIT}: {str(e)}") from e
    else:
        try:
            dspy.settings.configure(adapter=adapter, track_usage=True)
        except Exception:
            pass
    return True


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_openrouter_models(free_only: bool = False) -> Dict[str, str]:
    """Fetch live model catalog from OpenRouter (/api/v1/models)."""
    import urllib.request

    url = f"{OPENROUTER_API_BASE}/models"
    req = urllib.request.Request(url, headers={"User-Agent": "dspy-tweet-optimizer/7.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_models = payload.get("data", [])
        if not isinstance(raw_models, list) or not raw_models:
            return dict(AVAILABLE_MODELS)

        free_entries: List[tuple[str, str]] = []
        paid_entries: List[tuple[str, str]] = []

        for m in raw_models:
            model_id = (m.get("id") or "").strip()
            if not model_id:
                continue

            lower_id = model_id.lower()
            if any(skip in lower_id for skip in ("embed", "rerank", "transcribe", "whisper", "tts")):
                continue

            pricing = m.get("pricing") or {}
            try:
                p_prompt = float(pricing.get("prompt", -1))
                p_comp = float(pricing.get("completion", -1))
            except (TypeError, ValueError):
                p_prompt, p_comp = -1.0, -1.0

            is_free = (
                model_id == "openrouter/free"
                or model_id.endswith(":free")
                or (p_prompt == 0.0 and p_comp == 0.0)
            )

            name = (m.get("name") or model_id).strip()
            dspy_id = f"openrouter/{model_id}"

            if is_free:
                label = f"🆓 {name} [{model_id}]"
                free_entries.append((label, dspy_id))
            elif not free_only:
                label = f"{name} [{model_id}]"
                paid_entries.append((label, dspy_id))

        free_entries.sort(key=lambda item: (0 if item[1] == "openrouter/openrouter/free" else 1, item[0].lower()))
        paid_entries.sort(key=lambda item: item[0].lower())

        result: Dict[str, str] = {}
        for label, dspy_id in free_entries + paid_entries:
            result[label] = dspy_id

        return result if result else dict(AVAILABLE_MODELS)
    except Exception:
        return dict(AVAILABLE_MODELS)


def save_categories(categories: List[Any], filepath: str = CATEGORIES_FILE) -> None:
    try:
        normalized = normalize_categories(categories)
        payload = [cat.model_dump() for cat in normalized]
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    except Exception as e:
        st.error(f"{ERROR_SAVE_CATEGORIES}: {str(e)}")


def load_categories(
    filepath: str = CATEGORIES_FILE,
    defaults: Optional[List[Dict[str, object]]] = None,
) -> List[CategoryConfig]:
    fallback = defaults if defaults is not None else DEFAULT_CATEGORIES
    try:
        if os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                return normalize_categories(raw)
        default_cats = normalize_categories(fallback)
        save_categories(default_cats, filepath)
        return default_cats
    except Exception as e:
        st.error(f"{ERROR_LOAD_CATEGORIES}: {str(e)}")
        return normalize_categories(fallback)


def load_thread_categories() -> List[CategoryConfig]:
    return load_categories(filepath=THREAD_CATEGORIES_FILE, defaults=DEFAULT_THREAD_CATEGORIES)


def save_thread_categories(categories: List[Any]) -> None:
    save_categories(categories, filepath=THREAD_CATEGORIES_FILE)


def save_settings(settings: Dict[str, Any]) -> None:
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
    except Exception as e:
        st.error(f"{ERROR_SAVE_SETTINGS}: {str(e)}")


def get_default_settings() -> Dict[str, Any]:
    return {
        "selected_model": DEFAULT_MODEL,
        "evaluator_model": DEFAULT_EVALUATOR_MODEL,
        "iterations": DEFAULT_ITERATIONS,
        "patience": DEFAULT_PATIENCE,
        "use_cache": DEFAULT_USE_CACHE,
        "adapter": DEFAULT_ADAPTER,
        "use_parallel_angles": DEFAULT_PARALLEL_ANGLES,
        "enable_streaming": DEFAULT_ENABLE_STREAMING,
        "use_compiled_voice": DEFAULT_USE_COMPILED_VOICE,
    }


def load_settings() -> Dict[str, Any]:
    try:
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                settings = json.load(f)
            if isinstance(settings, dict):
                merged = get_default_settings()
                merged.update(settings)
                return merged
        defaults = get_default_settings()
        save_settings(defaults)
        return defaults
    except Exception as e:
        st.error(f"{ERROR_LOAD_SETTINGS}: {str(e)}")
        return get_default_settings()


def save_input_history(history: List[str]) -> None:
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
    except Exception as e:
        st.error(f"{ERROR_SAVE_HISTORY}: {str(e)}")


def load_input_history() -> List[str]:
    try:
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
            return history if isinstance(history, list) else []
        return []
    except Exception as e:
        st.error(f"{ERROR_LOAD_HISTORY}: {str(e)}")
        return []


def add_to_input_history(history: List[str], new_input: str) -> List[str]:
    new_input = new_input.strip()
    if not new_input:
        return history
    updated = [item for item in history if item != new_input]
    updated.insert(0, new_input)
    return updated[:MAX_HISTORY_ITEMS]


def load_optimization_history() -> List[OptimizationRecord]:
    try:
        if os.path.exists(OPTIMIZATION_HISTORY_FILE):
            with open(OPTIMIZATION_HISTORY_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                return [OptimizationRecord(**item) for item in raw]
    except Exception:
        pass
    return []


def save_optimization_history(records: List[OptimizationRecord]) -> None:
    try:
        payload = [rec.model_dump() for rec in records[:MAX_OPTIMIZATION_HISTORY_ITEMS]]
        with open(OPTIMIZATION_HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    except Exception as e:
        st.error(f"Failed to save optimization history: {str(e)}")


def add_optimization_record(
    records: List[OptimizationRecord],
    new_record: OptimizationRecord,
) -> List[OptimizationRecord]:
    updated = [new_record] + list(records)
    return updated[:MAX_OPTIMIZATION_HISTORY_ITEMS]


def format_tweet_for_display(tweet: str) -> str:
    return tweet.strip()


def calculate_tweet_length(tweet: str) -> int:
    return tweet_effective_length(tweet)


__all__ = [
    "get_dspy_adapter",
    "fetch_openrouter_models",
    "get_dspy_lm",
    "get_evaluator_lm",
    "initialize_dspy",
    "save_categories",
    "load_categories",
    "load_thread_categories",
    "save_thread_categories",
    "save_settings",
    "load_settings",
    "get_default_settings",
    "save_input_history",
    "load_input_history",
    "add_to_input_history",
    "load_optimization_history",
    "save_optimization_history",
    "add_optimization_record",
    "format_tweet_for_display",
    "calculate_tweet_length",
    "is_valid_tweet",
]
