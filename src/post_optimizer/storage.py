"""
Pure Python atomic JSON persistence layer (zero Streamlit dependency).
Returns clean data structures and raises StorageError on write/read failures instead of calling UI APIs.
"""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from post_optimizer.constants import (
    CATEGORIES_FILE,
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_ADAPTER,
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_ENABLE_STREAMING,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_FREE_MODELS_ONLY,
    DEFAULT_ITERATIONS,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEFAULT_OPTIMIZATION_STRATEGY,
    DEFAULT_PARALLEL_ANGLES,
    DEFAULT_PATIENCE,
    DEFAULT_PERSONA_ID,
    DEFAULT_PLATFORM_ID,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_STUDIO_MODE,
    DEFAULT_USE_CACHE,
    DEFAULT_USE_COMPILED_VOICE,
    DEFAULT_VOICE_STRATEGY,
    DEFAULT_WARMTH_LEVEL,
    HISTORY_FILE,
    MAX_HISTORY_ITEMS,
    MAX_OPTIMIZATION_HISTORY_ITEMS,
    OPTIMIZATION_HISTORY_FILE,
    PLATFORM_CATEGORIES_FILE,
    SETTINGS_FILE,
    THREAD_CATEGORIES_FILE,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.helpers import normalize_categories
from post_optimizer.lm_factory import get_available_adapters
from post_optimizer.models import CategoryConfig, OptimizationRecord
from post_optimizer.openrouter import is_free_model_id
from post_optimizer.platforms import (
    ARABIC_DIALECT_PRESETS,
    PLATFORM_PROFILES,
)

logger = logging.getLogger(__name__)


class StorageError(RuntimeError):
    """Structured storage failure raised by pure Python persistence helpers."""


def atomic_write_json(path: str, payload: Any, ensure_ascii: bool = False) -> None:
    """Atomically write JSON via temp file + fsync + os.replace to prevent file truncation."""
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
    except Exception as e:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise StorageError(f"Failed to write {path}: {e}") from e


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
        "arabic_dialect": DEFAULT_ARABIC_DIALECT,
        "register_pack_id": DEFAULT_REGISTER_PACK_ID,
        "warmth_level": DEFAULT_WARMTH_LEVEL,
        "free_models_only": DEFAULT_FREE_MODELS_ONLY,
        "studio_mode": DEFAULT_STUDIO_MODE,
        "optimization_strategy": DEFAULT_OPTIMIZATION_STRATEGY,
        "voice_strategy": DEFAULT_VOICE_STRATEGY,
    }


def load_all_platform_categories(
    platform_categories_file: str = PLATFORM_CATEGORIES_FILE,
    legacy_single_file: str = CATEGORIES_FILE,
    legacy_thread_file: str = THREAD_CATEGORIES_FILE,
) -> Dict[str, List[CategoryConfig]]:
    result: Dict[str, List[CategoryConfig]] = {
        pid: [CategoryConfig(**c.model_dump()) for c in prof.default_categories]
        for pid, prof in PLATFORM_PROFILES.items()
    }

    for legacy_path, pid in (
        (legacy_single_file, "x_single"),
        (legacy_thread_file, "x_thread"),
    ):
        if os.path.exists(legacy_path):
            try:
                with open(legacy_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, list) and raw:
                    result[pid] = normalize_categories(raw)
            except Exception as e:
                logger.warning("Failed to migrate legacy categories %s: %s", legacy_path, e)

    if os.path.exists(platform_categories_file):
        try:
            with open(platform_categories_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                for pid, raw_list in saved.items():
                    if pid in result and isinstance(raw_list, list) and raw_list:
                        result[pid] = normalize_categories(raw_list)
        except Exception as e:
            logger.warning("Failed to load platform categories %s: %s", platform_categories_file, e)

    return result


def save_all_platform_categories(
    platform_categories: Dict[str, List[CategoryConfig]],
    platform_categories_file: str = PLATFORM_CATEGORIES_FILE,
) -> None:
    payload = {
        pid: [cat.model_dump() for cat in normalize_categories(cats)]
        for pid, cats in platform_categories.items()
    }
    atomic_write_json(platform_categories_file, payload, ensure_ascii=False)


def save_settings(
    settings: Dict[str, Any],
    settings_file: str = SETTINGS_FILE,
) -> None:
    atomic_write_json(settings_file, settings, ensure_ascii=False)


def load_settings(settings_file: str = SETTINGS_FILE) -> Dict[str, Any]:
    try:
        if os.path.exists(settings_file):
            with open(settings_file, "r", encoding="utf-8") as f:
                settings = json.load(f)
            if isinstance(settings, dict):
                merged = get_default_settings()
                merged.update(settings)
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

                valid_adapters = set(get_available_adapters().values())
                if merged.get("adapter") not in valid_adapters:
                    merged["adapter"] = DEFAULT_ADAPTER

                if merged.get("arabic_dialect") not in ARABIC_DIALECT_PRESETS:
                    merged["arabic_dialect"] = DEFAULT_ARABIC_DIALECT

                if merged.get("warmth_level") not in ("", *WARMTH_LEVEL_ORDER):
                    merged["warmth_level"] = DEFAULT_WARMTH_LEVEL

                if merged.get("studio_mode") not in ("creator", "lab"):
                    merged["studio_mode"] = DEFAULT_STUDIO_MODE

                if merged.get("optimization_strategy") not in (
                    "pairwise",
                    "hill_climbing",
                ):
                    merged["optimization_strategy"] = DEFAULT_OPTIMIZATION_STRATEGY

                if merged.get("voice_strategy") not in (
                    "dynamic_few_shot",
                    "gepa",
                    "hybrid",
                ):
                    merged["voice_strategy"] = DEFAULT_VOICE_STRATEGY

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
        save_settings(defaults, settings_file=settings_file)
        return defaults
    except Exception as e:
        logger.warning("Failed to load settings from %s: %s", settings_file, e)
        return get_default_settings()


def save_input_history(
    history: List[str],
    history_file: str = HISTORY_FILE,
) -> None:
    atomic_write_json(history_file, history, ensure_ascii=False)


def load_input_history(history_file: str = HISTORY_FILE) -> List[str]:
    try:
        if os.path.exists(history_file):
            with open(history_file, "r", encoding="utf-8") as f:
                history = json.load(f)
            return history if isinstance(history, list) else []
        return []
    except Exception as e:
        logger.warning("Failed to load input history from %s: %s", history_file, e)
        return []


def add_to_input_history(history: List[str], new_input: str) -> List[str]:
    new_input = new_input.strip()
    if not new_input:
        return history
    updated = [item for item in history if item != new_input]
    updated.insert(0, new_input)
    return updated[:MAX_HISTORY_ITEMS]


def load_optimization_history(
    optimization_history_file: str = OPTIMIZATION_HISTORY_FILE,
) -> List[OptimizationRecord]:
    if not os.path.exists(optimization_history_file):
        return []
    try:
        with open(optimization_history_file, "r", encoding="utf-8") as f:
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
            optimization_history_file,
            len(records),
        )
    return records


def save_optimization_history(
    records: List[OptimizationRecord],
    optimization_history_file: str = OPTIMIZATION_HISTORY_FILE,
) -> None:
    payload = [rec.model_dump() for rec in records[:MAX_OPTIMIZATION_HISTORY_ITEMS]]
    atomic_write_json(optimization_history_file, payload, ensure_ascii=False)


def add_optimization_record(
    records: List[OptimizationRecord],
    new_record: OptimizationRecord,
) -> List[OptimizationRecord]:
    updated = [new_record] + list(records)
    return updated[:MAX_OPTIMIZATION_HISTORY_ITEMS]
