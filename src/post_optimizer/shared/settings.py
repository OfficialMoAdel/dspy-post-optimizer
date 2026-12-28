"""
Pure leaf application settings defaults, builder, and normalization.
Depends only on domain constants, static platform presets, and `shared.text` —
never imports `config/`, `lm_factory`, `dspy`, `clients/`, or `streamlit`.
"""

from typing import Any, Collection, Dict, List, Optional

from post_optimizer.constants import (
    AVAILABLE_ADAPTERS,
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
    DEFAULT_WORKSPACE_ID,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.platforms import ARABIC_DIALECT_PRESETS, PLATFORM_PROFILES
from post_optimizer.shared.text import is_free_model_id


def get_default_settings() -> Dict[str, Any]:
    """Return baseline application settings derived from domain constants."""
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


def normalize_settings(
    raw: Dict[str, Any],
    *,
    ensure_workspace_id: bool = True,
    valid_adapters: Optional[Collection[str]] = None,
) -> Dict[str, Any]:
    """Merge raw settings over defaults and clamp invalid platform/adapter/dialect/mode values."""
    merged = get_default_settings()
    merged.update(raw)

    valid_active = [
        p for p in (merged.get("active_platforms") or []) if p in PLATFORM_PROFILES
    ]
    if not valid_active:
        valid_active = list(DEFAULT_ACTIVE_PLATFORMS)
    merged["active_platforms"] = valid_active
    if merged.get("platform_id") not in valid_active:
        merged["platform_id"] = valid_active[0]

    allowed_adapters = (
        set(valid_adapters)
        if valid_adapters is not None
        else set(AVAILABLE_ADAPTERS.values())
    )
    if merged.get("adapter") not in allowed_adapters:
        merged["adapter"] = DEFAULT_ADAPTER

    if merged.get("arabic_dialect") not in ARABIC_DIALECT_PRESETS:
        merged["arabic_dialect"] = DEFAULT_ARABIC_DIALECT

    if merged.get("warmth_level") not in ("", *WARMTH_LEVEL_ORDER):
        merged["warmth_level"] = DEFAULT_WARMTH_LEVEL

    if merged.get("studio_mode") not in ("creator", "lab"):
        merged["studio_mode"] = DEFAULT_STUDIO_MODE

    if merged.get("optimization_strategy") not in ("pairwise", "hill_climbing"):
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

    if ensure_workspace_id and not merged.get("active_workspace_id"):
        merged["active_workspace_id"] = DEFAULT_WORKSPACE_ID

    return merged


def build_settings_dict(
    selected_model: str,
    iterations: int,
    patience: int,
    use_cache: bool,
    evaluator_model: Optional[str] = None,
    adapter: str = DEFAULT_ADAPTER,
    use_parallel_angles: bool = DEFAULT_PARALLEL_ANGLES,
    enable_streaming: bool = DEFAULT_ENABLE_STREAMING,
    use_compiled_voice: bool = DEFAULT_USE_COMPILED_VOICE,
    platform_id: str = DEFAULT_PLATFORM_ID,
    active_platforms: Optional[List[str]] = None,
    persona_id: str = DEFAULT_PERSONA_ID,
    language: str = DEFAULT_LANGUAGE,
    free_models_only: bool = DEFAULT_FREE_MODELS_ONLY,
    arabic_dialect: str = DEFAULT_ARABIC_DIALECT,
    studio_mode: str = DEFAULT_STUDIO_MODE,
    optimization_strategy: str = DEFAULT_OPTIMIZATION_STRATEGY,
    active_workspace_id: str = DEFAULT_WORKSPACE_ID,
    voice_strategy: str = DEFAULT_VOICE_STRATEGY,
    register_pack_id: str = DEFAULT_REGISTER_PACK_ID,
    warmth_level: str = DEFAULT_WARMTH_LEVEL,
) -> Dict[str, Any]:
    """Construct a persistable settings dictionary from explicit studio configuration values."""
    return {
        "selected_model": selected_model,
        "evaluator_model": evaluator_model or selected_model,
        "iterations": iterations,
        "patience": patience,
        "use_cache": use_cache,
        "adapter": adapter,
        "use_parallel_angles": use_parallel_angles,
        "enable_streaming": enable_streaming,
        "use_compiled_voice": use_compiled_voice,
        "platform_id": platform_id,
        "active_platforms": active_platforms or list(DEFAULT_ACTIVE_PLATFORMS),
        "persona_id": persona_id,
        "language": language,
        "free_models_only": free_models_only,
        "arabic_dialect": arabic_dialect,
        "studio_mode": studio_mode,
        "optimization_strategy": optimization_strategy,
        "active_workspace_id": active_workspace_id,
        "voice_strategy": voice_strategy,
        "register_pack_id": register_pack_id,
        "warmth_level": warmth_level,
    }
