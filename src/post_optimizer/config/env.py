"""
Explicit lazy `.env` loader (zero import-time side effects, zero Streamlit dependency).
Preserves live `.env` reloads for `OPENROUTER_API_KEY` unless the key was originally supplied
via the process environment.
"""

import os
import threading
from pathlib import Path
from typing import Set, Union

from dotenv import load_dotenv

_LOADED_ENV_PATHS: Set[str] = set()
_ENV_LOAD_LOCK = threading.Lock()


def reset_loaded_env_cache() -> None:
    """Clear the idempotent `.env` loaded-path cache (does not roll back `os.environ`)."""
    with _ENV_LOAD_LOCK:
        _LOADED_ENV_PATHS.clear()


def ensure_env_loaded(env_file: Union[str, Path]) -> None:
    """
    Idempotently load non-secret environment variables from `env_file` without overriding
    process environment variables and without pinning `OPENROUTER_API_KEY` into `os.environ`
    when it was not supplied by the process environment.
    """
    path = Path(env_file)
    if not path.exists():
        return
    resolved = str(path.resolve())
    with _ENV_LOAD_LOCK:
        if resolved in _LOADED_ENV_PATHS:
            return

        had_process_api_key = "OPENROUTER_API_KEY" in os.environ
        load_dotenv(path)
        if not had_process_api_key:
            # Keep live .env reloads authoritative unless OPENROUTER_API_KEY was supplied via process env
            os.environ.pop("OPENROUTER_API_KEY", None)
        _LOADED_ENV_PATHS.add(resolved)
