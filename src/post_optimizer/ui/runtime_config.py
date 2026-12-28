"""Typed runtime configuration contracts for the Streamlit Studio UI."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

from post_optimizer.models import (
    CompiledProfileInfo,
    ModelPricing,
    PersonaPreset,
    PlatformProfile,
    Workspace,
)


@dataclass(frozen=True)
class UiRuntimeDeps:
    """
    Injected UI runtime dependencies constructed in `ui/app.py` so `ui/sidebar.py`
    and `ui/tabs/*` honor every test monkeypatch seam on `post_optimizer.ui.app.*`
    and `post_optimizer.ui.cache.*` without hitting the live network.
    """

    cached_openrouter_catalog: Callable[..., Tuple[Dict[str, str], Dict[str, ModelPricing]]]
    cached_get_profile_info: Callable[..., CompiledProfileInfo]
    initialize_dspy: Callable[..., bool]
    get_dspy_lm: Callable[..., Any]
    get_evaluator_lm: Callable[..., Any]
    fetch_catalog_and_pricing: Callable[..., Tuple[Dict[str, str], Dict[str, ModelPricing]]]
    persist_current_settings: Callable[..., None]
    switch_active_workspace: Callable[[Workspace], None]


@dataclass(frozen=True)
class StudioRuntimeConfig:
    """Immutable snapshot of active sidebar configuration for a single Streamlit render pass."""

    active_workspace: Workspace
    available_models: Dict[str, str]
    pricing_map: Dict[str, ModelPricing]
    active_platform: PlatformProfile
    active_platforms: List[str]
    active_persona: PersonaPreset
    output_language: str
    arabic_dialect: str
    register_pack_id: str
    warmth_level: str
    studio_mode: str
    optimization_strategy: str
    voice_strategy: str
    gen_model: str
    eval_model: str
    adapter_key: str
    use_parallel: bool
    enable_streaming: bool
    active_compiled_voice: bool
    iterations: int
    patience: int
