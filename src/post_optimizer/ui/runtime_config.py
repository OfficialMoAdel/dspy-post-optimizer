"""Typed runtime configuration contracts for the Streamlit Studio UI."""

from dataclasses import dataclass
from typing import Dict, List

from post_optimizer.models import (
    ModelPricing,
    PersonaPreset,
    PlatformProfile,
    Workspace,
)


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
