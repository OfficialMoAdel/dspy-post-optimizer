"""Surgical post steering + deterministic Lock Hook service (zero Streamlit)."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import dspy

from post_optimizer.config.container import AppContainer
from post_optimizer.core.gepa_trainer import apply_compiled_profile_to_module
from post_optimizer.core.prompt_formatting import build_platform_context_note
from post_optimizer.core.steerer import (
    SurgicalPostSteererModule,
    extract_first_line_hook,
)
from post_optimizer.core.telemetry import collect_lm_history_usage, snapshot_lm_history
from post_optimizer.core.voice_learning import retrieve_dynamic_few_shot_winners
from post_optimizer.models import (
    GlossaryEntry,
    ModelPricing,
    OptimizationRecord,
    PersonaPreset,
    PlatformProfile,
    RegisterPack,
    SteerResult,
    TokenUsage,
    Workspace,
)
from post_optimizer.platforms import get_steering_preset
from post_optimizer.services.workspaces import resolve_container


@dataclass
class SteeringOutcome:
    """Structured result of a single surgical steering chip execution."""

    result: SteerResult
    usage: TokenUsage
    preset_label: str
    locked_prefix: str


def apply_surgical_steering(
    *,
    preset_id: str,
    original_concept: str,
    current_post: str,
    platform: PlatformProfile,
    persona: PersonaPreset,
    workspace: Workspace,
    output_language: str,
    arabic_dialect: str,
    fact_vault_text: str,
    banned_phrases: Sequence[str],
    steer_lm: dspy.LM,
    adapter: Any,
    voice_strategy: str = "dynamic_few_shot",
    use_compiled_voice: bool = False,
    manual_style_examples: Optional[Sequence[str]] = None,
    history_records: Optional[Sequence[OptimizationRecord]] = None,
    register_pack: Optional[RegisterPack] = None,
    workspace_glossary: Optional[Sequence[GlossaryEntry]] = None,
    warmth_level: str = "",
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
    steerer_module: Optional[SurgicalPostSteererModule] = None,
    container: Optional[AppContainer] = None,
) -> SteeringOutcome:
    """Apply one surgical steering chip (including deterministic Lock Hook when configured)."""
    preset = get_steering_preset(preset_id)
    steer_lang = preset.force_language or output_language
    steer_dialect = preset.force_dialect or arabic_dialect
    combined_input = "\n".join(
        part for part in (original_concept, current_post) if part and part.strip()
    )
    steer_ctx = build_platform_context_note(
        platform,
        persona,
        language=steer_lang,
        arabic_dialect=steer_dialect,
        fact_vault_text=fact_vault_text,
        register_pack=register_pack,
        input_text=combined_input,
        workspace_glossary=workspace_glossary,
        warmth_level=warmth_level,
        dialect_override=preset.force_dialect,
    )
    locked_prefix = (
        extract_first_line_hook(current_post) if preset.lock_first_line else ""
    )
    steerer = steerer_module or SurgicalPostSteererModule(platform=platform)
    if use_compiled_voice and voice_strategy in ("gepa", "hybrid"):
        apply_compiled_profile_to_module(
            steerer,
            platform.id,
            workspace_id=workspace.id,
            base_dir=container.voice_artifacts.base_dir if container is not None else None,
        )

    style_examples: List[str] = list(manual_style_examples or [])
    if voice_strategy in ("dynamic_few_shot", "hybrid"):
        effective_history = (
            list(history_records)
            if history_records is not None
            else resolve_container(container).runs.list_runs(workspace.id)
        )
        dyn_winners = retrieve_dynamic_few_shot_winners(
            query_text=original_concept or current_post,
            history_records=effective_history,
            platform_id=platform.id,
            top_k=3,
            register_pack=register_pack,
        )
        style_examples = dyn_winners + style_examples

    snap = snapshot_lm_history(steer_lm)
    with dspy.context(lm=steer_lm, adapter=adapter, track_usage=True):
        res = steerer(
            original_concept=original_concept,
            current_post=current_post,
            steering_instruction=preset.instruction,
            platform_context=steer_ctx,
            style_examples=style_examples,
            locked_prefix=locked_prefix,
            banned_phrases=banned_phrases,
            register_pack=register_pack,
            warmth_level=warmth_level,
            language=steer_lang,
        )
    steer_usage = collect_lm_history_usage(
        snap,
        steer_lm,
        fallback_usage=res.usage,
        pricing_map=pricing_map,
    )
    return SteeringOutcome(
        result=res,
        usage=steer_usage,
        preset_label=preset.label,
        locked_prefix=locked_prefix,
    )
