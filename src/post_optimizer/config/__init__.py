"""Application configuration and composition-root helpers (lazy exports to stay stdlib-only and cycle-free)."""

from typing import Any, List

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
    if name in ("ensure_env_loaded", "reset_loaded_env_cache"):
        from post_optimizer.config import env

        return getattr(env, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
