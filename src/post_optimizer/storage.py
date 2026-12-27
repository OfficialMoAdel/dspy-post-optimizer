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
    HISTORY_FILE,
    MAX_HISTORY_ITEMS,
    MAX_OPTIMIZATION_HISTORY_ITEMS,
    OPTIMIZATION_HISTORY_FILE,
    PLATFORM_CATEGORIES_FILE,
    SETTINGS_FILE,
    THREAD_CATEGORIES_FILE,
)
from post_optimizer.helpers import normalize_categories
from post_optimizer.lm_factory import get_available_adapters
from post_optimizer.models import CategoryConfig, OptimizationRecord
from post_optimizer.platforms import PLATFORM_PROFILES
from post_optimizer.shared.settings import get_default_settings, normalize_settings
from post_optimizer.shared.text import is_free_model_id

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
                return normalize_settings(
                    settings,
                    ensure_workspace_id=False,
                    valid_adapters=set(get_available_adapters().values()),
                )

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
