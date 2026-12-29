"""
Filesystem paths for data directories, SQLite database, legacy JSON files, and artifact folders.
Pure stdlib module (zero Streamlit, zero runtime assertions on `pyproject.toml` so non-editable
wheel installations work cleanly).
"""

import os
from pathlib import Path


def _expand(path: Path) -> Path:
    """Expand `~` without failing at import time when no home directory is resolvable."""
    try:
        return path.expanduser()
    except RuntimeError:
        return path


# src/post_optimizer/config/paths.py -> parents[3] == repository / project root
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
ENV_FILE: Path = _expand(
    Path(os.environ.get("POST_OPTIMIZER_ENV_FILE") or (PROJECT_ROOT / ".env"))
)
DATA_DIR: Path = _expand(
    Path(os.environ.get("POST_OPTIMIZER_DATA_DIR") or (PROJECT_ROOT / "data"))
)

DB_FILE = str(DATA_DIR / "post_optimizer.db")
BACKUP_DIR = str(DATA_DIR / "backups")

CATEGORIES_FILE = str(DATA_DIR / "categories.json")
THREAD_CATEGORIES_FILE = str(DATA_DIR / "thread_categories.json")
PLATFORM_CATEGORIES_FILE = str(DATA_DIR / "platform_categories.json")
SETTINGS_FILE = str(DATA_DIR / "settings.json")
HISTORY_FILE = str(DATA_DIR / "input_history.json")
OPTIMIZATION_HISTORY_FILE = str(DATA_DIR / "optimization_history.json")
COMPILED_PROFILES_DIR = str(DATA_DIR / "compiled_profiles")
REGISTER_PACKS_DIR = str(DATA_DIR / "register_packs")

__all__ = [
    "BACKUP_DIR",
    "CATEGORIES_FILE",
    "COMPILED_PROFILES_DIR",
    "DATA_DIR",
    "DB_FILE",
    "ENV_FILE",
    "HISTORY_FILE",
    "OPTIMIZATION_HISTORY_FILE",
    "PLATFORM_CATEGORIES_FILE",
    "PROJECT_ROOT",
    "REGISTER_PACKS_DIR",
    "SETTINGS_FILE",
    "THREAD_CATEGORIES_FILE",
]
