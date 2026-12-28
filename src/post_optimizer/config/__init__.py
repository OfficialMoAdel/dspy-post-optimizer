"""Application configuration and composition-root helpers (lazy container exports to avoid import cycles)."""

from typing import Any

from post_optimizer.config.env import ensure_env_loaded, reset_loaded_env_cache

__all__ = [
    "AppContainer",
    "build_container",
    "build_default_container",
    "ensure_env_loaded",
    "reset_loaded_env_cache",
]


def __getattr__(name: str) -> Any:
    if name in ("AppContainer", "build_container", "build_default_container"):
        from post_optimizer.config import container

        return getattr(container, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
