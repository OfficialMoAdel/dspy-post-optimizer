"""
File I/O, OpenRouter catalog fetching, per-platform categories, DSPy 3.5 adapter/LM management,
and history persistence (v8).
"""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import dspy
import streamlit as st
from dotenv import load_dotenv

from post_optimizer.constants import (
    AVAILABLE_ADAPTERS,
    AVAILABLE_MODELS,
    CATEGORIES_FILE,
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_ADAPTER,
    DEFAULT_ENABLE_STREAMING,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_FREE_MODELS_ONLY,
    DEFAULT_ITERATIONS,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEFAULT_PARALLEL_ANGLES,
    DEFAULT_PATIENCE,
    DEFAULT_PERSONA_ID,
    DEFAULT_PLATFORM_ID,
    DEFAULT_USE_CACHE,
    DEFAULT_USE_COMPILED_VOICE,
    ENV_FILE,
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
    PLATFORM_CATEGORIES_FILE,
    SETTINGS_FILE,
    THREAD_CATEGORIES_FILE,
    ERROR_DSPy_INIT,
)
from post_optimizer.helpers import is_valid_tweet, normalize_categories, tweet_effective_length
from post_optimizer.models import CategoryConfig, OptimizationRecord
from post_optimizer.platforms import PLATFORM_PROFILES, get_platform_profile

logger = logging.getLogger(__name__)

load_dotenv(ENV_FILE)

_ADAPTER_ATTR_MAP: Dict[str, str] = {
    "xml": "XMLAdapter",
    "json": "JSONAdapter",
    "chat": "ChatAdapter",
}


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


def is_free_model_id(model_id: str) -> bool:
    """Return True if an OpenRouter model ID refers to a free-tier model."""
    lower = (model_id or "").strip().lower()
    return lower == "openrouter/openrouter/free" or lower.endswith(":free")


def _atomic_write_json(path: str, payload: Any, ensure_ascii: bool = False) -> None:
    """Atomically write JSON to disk via temp file + os.replace to prevent corruption."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            json.dump(payload, tmp_file, indent=2, ensure_ascii=ensure_ascii)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, str(target))
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def get_dspy_adapter(adapter_key: str = DEFAULT_ADAPTER) -> Any:
    key = (adapter_key or DEFAULT_ADAPTER).lower().strip()
    attr = _ADAPTER_ATTR_MAP.get(key)
    if attr and hasattr(dspy, attr):
        return getattr(dspy, attr)()
    if hasattr(dspy, "XMLAdapter"):
        return dspy.XMLAdapter()
    return dspy.ChatAdapter()


@st.cache_resource
def _get_base_dspy_lm(model_name: str, temperature: float, use_cache: bool) -> dspy.LM:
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
    try:
        base_lm = _get_base_dspy_lm(model_name, round(temperature, 2), use_cache)
        if rollout_id is not None and temperature > 0:
            return base_lm.copy(
                rollout_id=rollout_id, temperature=round(temperature, 2)
            )
        return base_lm
    except Exception as e:
        raise RuntimeError(f"Failed to create LM ({model_name}): {str(e)}") from e


def get_evaluator_lm(
    model_name: str = DEFAULT_EVALUATOR_MODEL,
    use_cache: bool = DEFAULT_USE_CACHE,
) -> dspy.LM:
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
    import urllib.request

    url = f"{OPENROUTER_API_BASE}/models"
    req = urllib.request.Request(
        url, headers={"User-Agent": "dspy-social-optimizer/8.0"}
    )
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
            if any(
                skip in lower_id
                for skip in ("embed", "rerank", "transcribe", "whisper", "tts")
            ):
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

        free_entries.sort(
            key=lambda item: (
                0 if item[1] == "openrouter/openrouter/free" else 1,
                item[0].lower(),
            )
        )
        paid_entries.sort(key=lambda item: item[0].lower())

        result: Dict[str, str] = {}
        for label, dspy_id in free_entries + paid_entries:
            result[label] = dspy_id

        return result if result else dict(AVAILABLE_MODELS)
    except Exception:
        return dict(AVAILABLE_MODELS)


def load_all_platform_categories() -> Dict[str, List[CategoryConfig]]:
    """
    Load per-platform categories from `platform_categories.json`, seamlessly migrating
    legacy `categories.json` (x_single) and `thread_categories.json` (x_thread).
    """
    result: Dict[str, List[CategoryConfig]] = {
        pid: [CategoryConfig(**c.model_dump()) for c in prof.default_categories]
        for pid, prof in PLATFORM_PROFILES.items()
    }

    # Migrate legacy files if present
    for legacy_path, pid in (
        (CATEGORIES_FILE, "x_single"),
        (THREAD_CATEGORIES_FILE, "x_thread"),
    ):
        if os.path.exists(legacy_path):
            try:
                with open(legacy_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, list) and raw:
                    result[pid] = normalize_categories(raw)
            except Exception:
                pass

    if os.path.exists(PLATFORM_CATEGORIES_FILE):
        try:
            with open(PLATFORM_CATEGORIES_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                for pid, raw_list in saved.items():
                    if pid in result and isinstance(raw_list, list) and raw_list:
                        result[pid] = normalize_categories(raw_list)
        except Exception as e:
            st.error(f"{ERROR_LOAD_CATEGORIES}: {str(e)}")

    return result


def save_all_platform_categories(
    platform_categories: Dict[str, List[CategoryConfig]],
) -> None:
    try:
        payload = {
            pid: [cat.model_dump() for cat in normalize_categories(cats)]
            for pid, cats in platform_categories.items()
        }
        _atomic_write_json(PLATFORM_CATEGORIES_FILE, payload, ensure_ascii=False)
    except Exception as e:
        st.error(f"{ERROR_SAVE_CATEGORIES}: {str(e)}")


def save_settings(settings: Dict[str, Any]) -> None:
    try:
        _atomic_write_json(SETTINGS_FILE, settings, ensure_ascii=False)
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
        "platform_id": DEFAULT_PLATFORM_ID,
        "active_platforms": list(DEFAULT_ACTIVE_PLATFORMS),
        "persona_id": DEFAULT_PERSONA_ID,
        "language": DEFAULT_LANGUAGE,
        "free_models_only": DEFAULT_FREE_MODELS_ONLY,
    }


def load_settings() -> Dict[str, Any]:
    try:
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                settings = json.load(f)
            if isinstance(settings, dict):
                merged = get_default_settings()
                merged.update(settings)
                # Ensure active_platforms is valid and non-empty
                valid_active = [
                    p
                    for p in merged.get("active_platforms", [])
                    if p in PLATFORM_PROFILES
                ]
                if not valid_active:
                    valid_active = list(DEFAULT_ACTIVE_PLATFORMS)
                merged["active_platforms"] = valid_active
                if merged.get("platform_id") not in valid_active:
                    merged["platform_id"] = valid_active[0]
                # Ensure saved adapter is actually supported
                valid_adapters = set(get_available_adapters().values())
                if merged.get("adapter") not in valid_adapters:
                    merged["adapter"] = DEFAULT_ADAPTER
                # Never silently clobber saved paid models due to default free_models_only=True
                has_paid_model = not is_free_model_id(
                    str(merged.get("selected_model", ""))
                ) or not is_free_model_id(str(merged.get("evaluator_model", "")))
                if has_paid_model:
                    merged["free_models_only"] = False
                return merged
        defaults = get_default_settings()
        if not is_free_model_id(defaults["selected_model"]) or not is_free_model_id(
            defaults["evaluator_model"]
        ):
            defaults["free_models_only"] = False
        save_settings(defaults)
        return defaults
    except Exception as e:
        st.error(f"{ERROR_LOAD_SETTINGS}: {str(e)}")
        return get_default_settings()


def save_input_history(history: List[str]) -> None:
    try:
        _atomic_write_json(HISTORY_FILE, history, ensure_ascii=False)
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
    if not os.path.exists(OPTIMIZATION_HISTORY_FILE):
        return []
    try:
        with open(OPTIMIZATION_HISTORY_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as e:
        logger.warning("Failed to parse optimization history JSON: %s", e)
        return []

    if not isinstance(raw, list):
        return []

    records: List[OptimizationRecord] = []
    skipped = 0
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            skipped += 1
            continue
        try:
            item_copy = dict(item)
            if "platform_id" not in item_copy:
                legacy_mode = item_copy.get("mode", "single")
                item_copy["platform_id"] = (
                    "x_thread" if legacy_mode == "thread" else "x_single"
                )
            records.append(OptimizationRecord(**item_copy))
        except Exception as e:
            skipped += 1
            logger.warning(
                "Skipping malformed optimization history entry #%d: %s", idx, e
            )

    if skipped > 0:
        logger.warning(
            "Skipped %d malformed record(s) while loading %s; preserved %d valid record(s).",
            skipped,
            OPTIMIZATION_HISTORY_FILE,
            len(records),
        )
    return records


def save_optimization_history(records: List[OptimizationRecord]) -> None:
    try:
        payload = [rec.model_dump() for rec in records[:MAX_OPTIMIZATION_HISTORY_ITEMS]]
        _atomic_write_json(OPTIMIZATION_HISTORY_FILE, payload, ensure_ascii=False)
    except Exception as e:
        st.error(f"Failed to save optimization history: {str(e)}")


def add_optimization_record(
    records: List[OptimizationRecord],
    new_record: OptimizationRecord,
) -> List[OptimizationRecord]:
    updated = [new_record] + list(records)
    return updated[:MAX_OPTIMIZATION_HISTORY_ITEMS]


__all__ = [
    "get_available_adapters",
    "is_free_model_id",
    "get_dspy_adapter",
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
