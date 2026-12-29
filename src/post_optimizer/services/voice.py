"""
Voice Learning & GEPA Profile service (zero Streamlit):
coordinates GEPA compilation, dual-delete (artifact files + SQLite `voice_profiles`),
profile inspection, dynamic few-shot retrieval, nudge status, and A/B benchmarks.
"""

from typing import Any, List, Optional, Sequence, Tuple, Union

import dspy

from post_optimizer.config.container import AppContainer
from post_optimizer.constants import DEFAULT_WORKSPACE_ID
from post_optimizer.core.gepa_trainer import (
    apply_compiled_profile_to_module,
    build_gepa_dataset,
    compile_voice_with_gepa,
    is_gepa_available,
)
from post_optimizer.core.gepa_trainer import (
    get_profile_info as _core_get_profile_info,
)
from post_optimizer.core.gepa_trainer import (
    get_profile_path as _core_get_profile_path,
)
from post_optimizer.core.voice_learning import (
    compute_voice_nudge_status,
    retrieve_dynamic_few_shot_winners,
    run_voice_strategy_ab_benchmark,
)
from post_optimizer.models import (
    CategoryConfig,
    CompiledProfileInfo,
    OptimizationRecord,
    RegisterPack,
    TokenUsage,
    VoiceABBenchmarkResult,
    VoiceNudgeStatus,
    VoiceProfileRecord,
    Workspace,
)
from post_optimizer.platforms import (
    PLATFORM_ALIASES,
    PLATFORM_PROFILES,
    get_platform_profile,
)
from post_optimizer.services.workspaces import resolve_container


def get_profile_path(
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> str:
    """Resolve compiled GEPA profile JSON path for `(workspace_id, platform_id)`."""
    base_dir = container.voice_artifacts.base_dir if container is not None else None
    return _core_get_profile_path(
        platform_id, workspace_id=workspace_id, base_dir=base_dir
    )


def get_profile_info(
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> CompiledProfileInfo:
    """Return compiled GEPA profile metadata for `(workspace_id, platform_id)`."""
    base_dir = container.voice_artifacts.base_dir if container is not None else None
    return _core_get_profile_info(
        platform_id, workspace_id=workspace_id, base_dir=base_dir
    )


def list_voice_profile_records(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    platform_id: Optional[str] = None,
    *,
    container: Optional[AppContainer] = None,
) -> List[VoiceProfileRecord]:
    return resolve_container(container).voice_profiles.list_voice_profiles(
        workspace_id, platform_id=platform_id
    )


def upsert_voice_profile_record(
    profile: VoiceProfileRecord,
    *,
    container: Optional[AppContainer] = None,
) -> VoiceProfileRecord:
    return resolve_container(container).voice_profiles.upsert_voice_profile(profile)


def delete_compiled_voice_profile(
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> bool:
    """Coordinated dual-delete: remove GEPA artifact files from disk and clean SQLite `voice_profiles`."""
    clean_pid = (platform_id or "").strip()
    if (
        clean_pid not in PLATFORM_PROFILES
        and clean_pid not in PLATFORM_ALIASES
    ):
        valid_ids = ", ".join(
            sorted(PLATFORM_PROFILES.keys() | PLATFORM_ALIASES.keys())
        )
        raise ValueError(
            f"Unknown platform_id '{platform_id}'. Expected one of: {valid_ids}."
        )
    c = resolve_container(container)
    prof = get_platform_profile(clean_pid)
    files_removed = c.voice_artifacts.delete_files(prof.id, workspace_id=workspace_id)
    deleted_rows = c.voice_profiles.delete_voice_profile(
        workspace_id, platform_id=prof.id, strategy="gepa"
    )
    return files_removed or deleted_rows > 0


def compile_and_register_voice_profile(
    *,
    platform_id: str,
    trainset: List[dspy.Example],
    categories: Sequence[Union[CategoryConfig, str]],
    generator_lm: dspy.LM,
    evaluator_lm: dspy.LM,
    reflection_lm: dspy.LM,
    adapter: Any,
    max_metric_calls: int = 16,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    dialect: str = "professional_modern",
    banned_phrases: Optional[Sequence[str]] = None,
    trained_on_count: Optional[int] = None,
    container: Optional[AppContainer] = None,
) -> Tuple[CompiledProfileInfo, TokenUsage]:
    """Compile a GEPA voice profile and persist its metadata record in SQLite."""
    c = resolve_container(container)
    info, usage = compile_voice_with_gepa(
        platform_id=platform_id,
        trainset=trainset,
        categories=categories,
        generator_lm=generator_lm,
        evaluator_lm=evaluator_lm,
        reflection_lm=reflection_lm,
        adapter=adapter,
        max_metric_calls=max_metric_calls,
        workspace_id=workspace_id,
        banned_phrases=banned_phrases,
        base_dir=c.voice_artifacts.base_dir,
    )
    c.voice_profiles.upsert_voice_profile(
        VoiceProfileRecord(
            workspace_id=workspace_id,
            platform_id=info.mode,
            dialect=dialect,
            strategy="gepa",
            artifact_path=info.path,
            val_metrics={
                "baseline_val_score": info.baseline_val_score,
                "best_val_score": info.best_val_score,
                "candidates_explored": info.candidates_explored,
            },
            trained_on_count=(
                trained_on_count
                if trained_on_count is not None
                else info.num_examples + info.val_examples
            ),
        )
    )
    return info, usage


def prepare_style_and_voice(
    *,
    workspace: Workspace,
    platform_id: str,
    query_text: str,
    voice_strategy: str,
    use_compiled_voice: bool,
    extra_style_examples: Optional[Sequence[str]] = None,
    register_pack: Optional[RegisterPack] = None,
    history_records: Optional[Sequence[OptimizationRecord]] = None,
    container: Optional[AppContainer] = None,
) -> Tuple[List[str], bool]:
    """Assemble merged style examples (dynamic few-shot + manual) and determine GEPA eligibility."""
    style_examples = [
        str(ex).strip() for ex in (extra_style_examples or []) if str(ex).strip()
    ]
    if voice_strategy in ("dynamic_few_shot", "hybrid"):
        history = (
            list(history_records)
            if history_records is not None
            else resolve_container(container).runs.list_runs(workspace.id)
        )
        dyn = retrieve_dynamic_few_shot_winners(
            query_text=query_text,
            history_records=history,
            platform_id=platform_id,
            top_k=3,
            register_pack=register_pack,
        )
        style_examples = dyn + style_examples

    profile_info = get_profile_info(
        platform_id, workspace_id=workspace.id, container=container
    )
    use_gepa = (
        use_compiled_voice
        and profile_info.exists
        and voice_strategy in ("gepa", "hybrid")
    )
    return style_examples, use_gepa


def get_voice_nudge_status(
    workspace_id: str,
    platform_id: str,
    history_records: Sequence[OptimizationRecord],
    *,
    container: Optional[AppContainer] = None,
) -> VoiceNudgeStatus:
    profiles = list_voice_profile_records(
        workspace_id=workspace_id, platform_id=platform_id, container=container
    )
    return compute_voice_nudge_status(
        workspace_id=workspace_id,
        platform_id=platform_id,
        history_records=history_records,
        voice_profiles=profiles,
    )


__all__ = [
    "VoiceABBenchmarkResult",
    "apply_compiled_profile_to_module",
    "build_gepa_dataset",
    "compile_and_register_voice_profile",
    "compute_voice_nudge_status",
    "delete_compiled_voice_profile",
    "get_profile_info",
    "get_profile_path",
    "get_voice_nudge_status",
    "is_gepa_available",
    "list_voice_profile_records",
    "prepare_style_and_voice",
    "retrieve_dynamic_few_shot_winners",
    "run_voice_strategy_ab_benchmark",
    "upsert_voice_profile_record",
]
