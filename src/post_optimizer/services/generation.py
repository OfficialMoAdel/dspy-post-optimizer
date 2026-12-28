"""
Unified generation, multi-angle weekly campaign, and parallel cascade repurposing service
(zero Streamlit; shared by CLI, MCP, and Streamlit UI).
Uses the unified `ContentOptimizer` protocol (`adapt_optimizer`) and typed request/response models.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import dspy
from pydantic import BaseModel, Field

from post_optimizer.config.container import AppContainer
from post_optimizer.constants import (
    DEFAULT_CAMPAIGN_ANGLE_IDS,
    DEFAULT_WORKSPACE_ID,
)
from post_optimizer.core.angles import (
    PairwiseJudgeModule,
    PairwiseTournamentOptimizer,
    ParallelAngleExplorerModule,
)
from post_optimizer.core.campaign import (
    MultiAngleCampaignGeneratorModule,
    export_campaign_markdown,
)
from post_optimizer.core.cascade import CascadeRepurposerModule
from post_optimizer.core.drift_gate import evaluate_drift
from post_optimizer.core.evaluator import ThreadEvaluatorModule, TweetEvaluatorModule
from post_optimizer.core.gepa_trainer import apply_compiled_profile_to_module
from post_optimizer.core.glossary import match_glossary_entries, merge_glossary_entries
from post_optimizer.core.hill_climbing import (
    HillClimbingOptimizer,
    SurgicalThreadOptimizer,
)
from post_optimizer.core.optimizer_contract import ContentOptimizer, adapt_optimizer
from post_optimizer.core.prompt_formatting import (
    build_platform_context_note,
    format_fact_vault_for_prompt,
)
from post_optimizer.core.register_packs import get_platform_register_shift
from post_optimizer.core.single_generator import TweetGeneratorModule
from post_optimizer.core.telemetry import collect_lm_history_usage, snapshot_lm_history
from post_optimizer.core.thread_engine import (
    SurgicalTweetRefinerModule,
    ThreadDrafterModule,
    ThreadOutlineModule,
)
from post_optimizer.models import (
    CampaignPlan,
    CascadeDraft,
    CategoryConfig,
    DriftReport,
    GlossaryEntry,
    ModelPricing,
    OptimizationRecord,
    OptimizationStepResult,
    RegisterPack,
    TokenUsage,
)
from post_optimizer.platforms import PLATFORM_PROFILES, get_platform_profile
from post_optimizer.services.voice import prepare_style_and_voice
from post_optimizer.services.workspaces import (
    resolve_container,
    resolve_runtime_defaults,
    resolve_workspace,
)
from post_optimizer.shared.text import detect_ai_slop


def build_debug_context(
    *,
    platform_id: str,
    register_pack: Optional[RegisterPack],
    query_text: str,
    workspace_glossary: Sequence[GlossaryEntry],
    style_examples: Sequence[str],
    fact_vault_text: str,
    platform_context: str,
    warmth_level: str = "",
    platform_contexts_by_target: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Assemble transparent prompt-debug telemetry (for CLI --debug-prompt / --show-examples)."""
    merged_gl = merge_glossary_entries(
        pack_entries=register_pack.glossary if register_pack else None,
        workspace_entries=workspace_glossary,
    )
    matched_gl = match_glossary_entries(query_text, merged_gl) if query_text else []
    payload: Dict[str, Any] = {
        "register_pack_id": register_pack.id if register_pack else "",
        "register_pack_name": register_pack.name if register_pack else "",
        "warmth_level": warmth_level
        or (register_pack.warmth_level if register_pack else ""),
        "platform_shift": (
            get_platform_register_shift(register_pack, platform_id)
            if register_pack
            else ""
        ),
        "matched_glossary": [e.model_dump() for e in matched_gl],
        "style_examples": list(style_examples),
        "fact_vault_text": fact_vault_text,
        "platform_context": platform_context,
    }
    if platform_contexts_by_target is not None:
        payload["platform_contexts_by_target"] = dict(platform_contexts_by_target)
    return payload


@dataclass
class GenerationRequest:
    """Typed parameters for post generation/optimization across CLI, MCP, and UI."""

    input_text: str
    platform_id: Optional[str] = None
    workspace_id: str = DEFAULT_WORKSPACE_ID
    persona_id: Optional[str] = None
    language: Optional[str] = None
    arabic_dialect: Optional[str] = None
    register_pack_id: Optional[str] = None
    warmth_level: Optional[str] = None
    strategy: str = "pairwise"
    voice_strategy: Optional[str] = None
    polish_draft: bool = False
    target_parts: int = 5
    iterations: int = 3
    patience: int = 2
    model: Optional[str] = None
    evaluator_model: Optional[str] = None
    adapter_key: Optional[str] = None
    style_examples: Optional[Sequence[str]] = None
    save_run: bool = True
    run_seed: int = 0
    reserve_numbering: bool = True
    enable_streaming: bool = False
    use_parallel: bool = True
    pricing_map: Optional[Dict[str, ModelPricing]] = None
    generator_lm: Optional[dspy.LM] = None
    evaluator_lm: Optional[dspy.LM] = None
    optimizer_override: Optional[Any] = None
    include_debug: bool = False
    on_step: Optional[Callable[[OptimizationStepResult], None]] = None
    on_status: Optional[Callable[[str], None]] = None
    on_token: Optional[Callable[[str], None]] = None
    should_stop: Optional[Callable[[], bool]] = None


class GeneratedPostResponse(BaseModel):
    """Structured result of `generate_post`."""

    run_id: Optional[int] = None
    workspace_id: str
    platform_id: str
    register_pack_id: str = ""
    warmth_level: str = ""
    kind: str
    best_content: Union[str, List[str]] = ""
    best_score: float = 0.0
    candidates: List[Dict[str, str]] = Field(default_factory=list)
    matchups: List[Dict[str, Any]] = Field(default_factory=list)
    ai_slop_found: List[str] = Field(default_factory=list)
    drift_report: DriftReport
    used_compiled_voice: bool = False
    voice_strategy: str = ""
    total_tokens: int = 0
    cost_usd: float = 0.0
    usage: Dict[str, Any] = Field(default_factory=dict)
    debug_context: Optional[Dict[str, Any]] = None


def build_optimizer(
    *,
    platform_id: str,
    workspace_id: str,
    strategy: str,
    categories: List[CategoryConfig],
    generator_lm: dspy.LM,
    evaluator_lm: dspy.LM,
    platform_context: str,
    adapter: Any,
    style_examples: List[str],
    use_gepa: bool,
    target_parts: int = 5,
    iterations: int = 3,
    patience: int = 2,
    run_seed: int = 0,
    reserve_numbering: bool = True,
    enable_streaming: bool = False,
    use_parallel: bool = True,
    polish_draft: bool = False,
    banned_phrases: Sequence[str] = (),
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
    register_pack: Optional[RegisterPack] = None,
    warmth_level: str = "",
    language: str = "auto",
    compiled_profiles_dir: Optional[str] = None,
) -> Tuple[ContentOptimizer, bool]:
    """Construct the appropriate `ContentOptimizer` and apply GEPA voice profiles when enabled."""
    prof = get_platform_profile(platform_id)
    compiled_loaded = False

    if prof.kind == "multi":
        angle_explorer = ParallelAngleExplorerModule() if use_parallel else None
        if angle_explorer is not None and use_gepa:
            if apply_compiled_profile_to_module(
                angle_explorer,
                prof.id,
                workspace_id=workspace_id,
                base_dir=compiled_profiles_dir,
            ):
                compiled_loaded = True
        drafter = ThreadDrafterModule(platform=prof)
        refiner = SurgicalTweetRefinerModule(platform=prof)
        if use_gepa:
            d_ok = apply_compiled_profile_to_module(
                drafter,
                prof.id,
                workspace_id=workspace_id,
                base_dir=compiled_profiles_dir,
            )
            r_ok = apply_compiled_profile_to_module(
                refiner,
                prof.id,
                workspace_id=workspace_id,
                base_dir=compiled_profiles_dir,
            )
            compiled_loaded = compiled_loaded or d_ok or r_ok
        opt: ContentOptimizer = SurgicalThreadOptimizer(
            outliner=ThreadOutlineModule(),
            drafter=drafter,
            refiner=refiner,
            evaluator=ThreadEvaluatorModule(),
            categories=categories,
            generator_lm=generator_lm,
            evaluator_lm=evaluator_lm,
            platform=prof,
            platform_context=platform_context,
            adapter=adapter,
            angle_explorer=angle_explorer,
            target_length=target_parts,
            max_iterations=iterations,
            patience=patience,
            style_examples=style_examples,
            run_seed=run_seed,
            reserve_numbering=reserve_numbering,
            enable_streaming=enable_streaming,
            banned_phrases=banned_phrases,
            pricing_map=pricing_map,
            register_pack=register_pack,
            warmth_level=warmth_level,
            language=language,
        )
        return opt, compiled_loaded

    if strategy == "hill_climbing":
        angle_explorer = ParallelAngleExplorerModule() if use_parallel else None
        if angle_explorer is not None and use_gepa:
            if apply_compiled_profile_to_module(
                angle_explorer,
                prof.id,
                workspace_id=workspace_id,
                base_dir=compiled_profiles_dir,
            ):
                compiled_loaded = True
        gen_mod = TweetGeneratorModule(platform=prof)
        if use_gepa:
            g_ok = apply_compiled_profile_to_module(
                gen_mod,
                prof.id,
                workspace_id=workspace_id,
                base_dir=compiled_profiles_dir,
            )
            compiled_loaded = compiled_loaded or g_ok
        opt = HillClimbingOptimizer(
            generator=gen_mod,
            evaluator=TweetEvaluatorModule(),
            categories=categories,
            generator_lm=generator_lm,
            evaluator_lm=evaluator_lm,
            platform=prof,
            platform_context=platform_context,
            adapter=adapter,
            angle_explorer=angle_explorer,
            max_iterations=iterations,
            patience=patience,
            style_examples=style_examples,
            run_seed=run_seed,
            enable_streaming=enable_streaming,
            polish_draft=polish_draft,
            banned_phrases=banned_phrases,
            pricing_map=pricing_map,
            register_pack=register_pack,
            warmth_level=warmth_level,
            language=language,
        )
        return opt, compiled_loaded

    pairwise_explorer = ParallelAngleExplorerModule()
    if use_gepa:
        compiled_loaded = apply_compiled_profile_to_module(
            pairwise_explorer,
            prof.id,
            workspace_id=workspace_id,
            base_dir=compiled_profiles_dir,
        )
    opt = PairwiseTournamentOptimizer(
        angle_explorer=pairwise_explorer,
        pairwise_judge=PairwiseJudgeModule(),
        evaluator=TweetEvaluatorModule(),
        categories=categories,
        generator_lm=generator_lm,
        evaluator_lm=evaluator_lm,
        platform=prof,
        platform_context=platform_context,
        adapter=adapter,
        style_examples=style_examples,
        run_seed=run_seed,
        polish_draft=polish_draft,
        banned_phrases=banned_phrases,
        pricing_map=pricing_map,
        register_pack=register_pack,
        warmth_level=warmth_level,
        language=language,
    )
    return opt, compiled_loaded


def generate_post(
    request: GenerationRequest,
    *,
    lm_factory: Optional[Callable[..., dspy.LM]] = None,
    eval_lm_factory: Optional[Callable[..., dspy.LM]] = None,
    container: Optional[AppContainer] = None,
) -> GeneratedPostResponse:
    """Generate/optimize a platform-native post headlessly with Workspace Fact Vault, Register Pack & Voice."""
    idea = (request.input_text or "").strip()
    if not idea:
        raise ValueError("input_text cannot be empty.")

    c = resolve_container(container)
    ws = resolve_workspace(request.workspace_id, container=c)
    cfg = resolve_runtime_defaults(
        ws,
        platform_id=request.platform_id,
        persona_id=request.persona_id,
        language=request.language,
        arabic_dialect=request.arabic_dialect,
        register_pack_id=request.register_pack_id,
        warmth_level=request.warmth_level,
        voice_strategy=request.voice_strategy,
        model=request.model,
        evaluator_model=request.evaluator_model,
        adapter_key=request.adapter_key,
        container=c,
    )
    prof = cfg["platform"]
    persona = cfg["persona"]
    active_pack: Optional[RegisterPack] = cfg["register_pack"]
    facts = c.knowledge.list_facts(ws.id)
    ws_glossary = c.knowledge.list_glossary(ws.id)
    fact_vault_text, banned_phrases = format_fact_vault_for_prompt(facts)
    platform_ctx = build_platform_context_note(
        prof,
        persona,
        language=cfg["language"],
        arabic_dialect=cfg["arabic_dialect"],
        fact_vault_text=fact_vault_text,
        register_pack=active_pack,
        input_text=idea,
        workspace_glossary=ws_glossary,
        warmth_level=cfg["warmth_level"],
    )
    rubrics = c.settings_rubrics.load_platform_rubrics(ws.id)
    categories = rubrics.get(prof.id, prof.default_categories)
    merged_style, use_gepa = prepare_style_and_voice(
        workspace=ws,
        platform_id=prof.id,
        query_text=idea,
        voice_strategy=cfg["voice_strategy"],
        use_compiled_voice=cfg["use_compiled_voice"],
        extra_style_examples=request.style_examples,
        register_pack=active_pack,
        container=c,
    )

    adapter = c.get_adapter(cfg["adapter_key"])
    create_lm = lm_factory or c.create_lm
    create_eval_lm = eval_lm_factory or c.create_eval_lm
    gen_lm = request.generator_lm or create_lm(cfg["model"], use_cache=cfg["use_cache"])
    eval_lm = request.evaluator_lm or create_eval_lm(
        cfg["evaluator_model"], use_cache=cfg["use_cache"]
    )

    compiled_loaded = False
    if request.optimizer_override is not None:
        optimizer = adapt_optimizer(request.optimizer_override)
    else:
        optimizer, compiled_loaded = build_optimizer(
            platform_id=prof.id,
            workspace_id=ws.id,
            strategy=request.strategy,
            categories=categories,
            generator_lm=gen_lm,
            evaluator_lm=eval_lm,
            platform_context=platform_ctx,
            adapter=adapter,
            style_examples=merged_style,
            use_gepa=use_gepa,
            target_parts=request.target_parts,
            iterations=request.iterations,
            patience=request.patience,
            run_seed=request.run_seed,
            reserve_numbering=request.reserve_numbering,
            enable_streaming=request.enable_streaming,
            use_parallel=request.use_parallel,
            polish_draft=request.polish_draft,
            banned_phrases=banned_phrases,
            pricing_map=request.pricing_map,
            register_pack=active_pack,
            warmth_level=cfg["warmth_level"],
            language=cfg["language"],
            compiled_profiles_dir=c.voice_artifacts.base_dir,
        )

    outcome = optimizer.execute(
        idea,
        on_step=request.on_step,
        on_status=request.on_status,
        on_token=request.on_token,
        should_stop=request.should_stop,
    )

    best_content = outcome.best_content
    best_score = (
        round(outcome.evaluation.weighted_score(), 2)
        if outcome.evaluation is not None
        else 0.0
    )
    iterations_run = outcome.iterations_run or 1
    candidates = list(outcome.candidates or [])
    matchups = [m.model_dump() for m in (outcome.matchups or [])]
    usage_dict = outcome.usage.model_dump()
    total_tokens = outcome.usage.total_tokens
    cost_usd = outcome.usage.cost_usd

    run_id: Optional[int] = None
    if request.save_run and best_content:
        rec = OptimizationRecord(
            workspace_id=ws.id,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            mode="thread" if prof.kind == "multi" else "single",
            platform_id=prof.id,
            input_text=idea,
            best_output=best_content,
            best_score=best_score,
            iterations_run=iterations_run,
            generator_model=cfg["model"],
            evaluator_model=cfg["evaluator_model"],
            categories=[cat.name for cat in categories],
            total_tokens=total_tokens,
            cost_usd=round(cost_usd, 6),
            adapter_used=cfg["adapter_key"],
            used_compiled_voice=compiled_loaded,
        )
        run_id = c.runs.add_run(rec, ws.id)

    joined_for_slop = (
        "\n\n".join(best_content)
        if isinstance(best_content, list)
        else str(best_content)
    )
    drift_report = evaluate_drift(
        joined_for_slop,
        register_pack=active_pack,
        warmth_level=cfg["warmth_level"],
        language=cfg["language"],
    )
    debug_ctx = (
        build_debug_context(
            platform_id=prof.id,
            register_pack=active_pack,
            query_text=idea,
            workspace_glossary=ws_glossary,
            style_examples=merged_style,
            fact_vault_text=fact_vault_text,
            platform_context=platform_ctx,
            warmth_level=cfg["warmth_level"],
        )
        if request.include_debug
        else None
    )
    return GeneratedPostResponse(
        run_id=run_id,
        workspace_id=ws.id,
        platform_id=prof.id,
        register_pack_id=cfg["register_pack_id"],
        warmth_level=cfg["warmth_level"]
        or (active_pack.warmth_level if active_pack else ""),
        kind=prof.kind,
        best_content=best_content,
        best_score=best_score,
        candidates=candidates,
        matchups=matchups,
        ai_slop_found=detect_ai_slop(joined_for_slop),
        drift_report=drift_report,
        used_compiled_voice=compiled_loaded,
        voice_strategy=cfg["voice_strategy"],
        total_tokens=total_tokens,
        cost_usd=round(cost_usd, 6),
        usage=usage_dict,
        debug_context=debug_ctx,
    )


@dataclass
class CampaignRequest:
    """Typed parameters for multi-angle weekly campaign generation."""

    source_brief: str
    platform_id: Optional[str] = None
    workspace_id: str = DEFAULT_WORKSPACE_ID
    angle_ids: Optional[Sequence[str]] = None
    persona_id: Optional[str] = None
    language: Optional[str] = None
    arabic_dialect: Optional[str] = None
    register_pack_id: Optional[str] = None
    warmth_level: Optional[str] = None
    voice_strategy: Optional[str] = None
    target_parts: int = 5
    model: Optional[str] = None
    adapter_key: Optional[str] = None
    extra_style_examples: Optional[Sequence[str]] = None
    history_records: Optional[Sequence[OptimizationRecord]] = None
    use_compiled_voice_override: Optional[bool] = None
    pricing_map: Optional[Dict[str, ModelPricing]] = None
    generator_lm: Optional[dspy.LM] = None
    campaign_module: Optional[MultiAngleCampaignGeneratorModule] = None
    include_debug: bool = False


class CampaignResponse(BaseModel):
    """Structured result of `generate_campaign`."""

    plan: CampaignPlan
    workspace_id: str
    register_pack_id: str = ""
    warmth_level: str = ""
    markdown: str = ""
    debug_context: Optional[Dict[str, Any]] = None


def generate_campaign(
    request: CampaignRequest,
    *,
    lm_factory: Optional[Callable[..., dspy.LM]] = None,
    campaign_module_cls: Callable[[], MultiAngleCampaignGeneratorModule] = MultiAngleCampaignGeneratorModule,
    container: Optional[AppContainer] = None,
) -> CampaignResponse:
    """Generate a 3–5 angle weekly campaign and return typed `CampaignResponse`."""
    brief = (request.source_brief or "").strip()
    if not brief:
        raise ValueError("source_brief cannot be empty.")

    c = resolve_container(container)
    ws = resolve_workspace(request.workspace_id, container=c)
    cfg = resolve_runtime_defaults(
        ws,
        platform_id=request.platform_id,
        persona_id=request.persona_id,
        language=request.language,
        arabic_dialect=request.arabic_dialect,
        register_pack_id=request.register_pack_id,
        warmth_level=request.warmth_level,
        voice_strategy=request.voice_strategy,
        model=request.model,
        adapter_key=request.adapter_key,
        container=c,
    )
    prof = cfg["platform"]
    persona = cfg["persona"]
    active_pack: Optional[RegisterPack] = cfg["register_pack"]
    facts = c.knowledge.list_facts(ws.id)
    ws_glossary = c.knowledge.list_glossary(ws.id)
    fact_vault_text, banned_phrases = format_fact_vault_for_prompt(facts)
    use_compiled = (
        request.use_compiled_voice_override
        if request.use_compiled_voice_override is not None
        else cfg["use_compiled_voice"]
    )
    merged_style, use_gepa = prepare_style_and_voice(
        workspace=ws,
        platform_id=prof.id,
        query_text=brief,
        voice_strategy=cfg["voice_strategy"],
        use_compiled_voice=use_compiled,
        extra_style_examples=request.extra_style_examples,
        register_pack=active_pack,
        history_records=request.history_records,
        container=c,
    )

    mod = request.campaign_module or campaign_module_cls()
    if use_gepa:
        apply_compiled_profile_to_module(
            mod,
            prof.id,
            workspace_id=ws.id,
            base_dir=c.voice_artifacts.base_dir,
        )

    create_lm = lm_factory or c.create_lm
    gen_lm = request.generator_lm or create_lm(cfg["model"], use_cache=cfg["use_cache"])
    adapter = c.get_adapter(cfg["adapter_key"])

    with dspy.context(lm=gen_lm, adapter=adapter, track_usage=True):
        plan = mod(
            source_brief=brief,
            platform=prof,
            persona=persona,
            angle_ids=request.angle_ids or list(DEFAULT_CAMPAIGN_ANGLE_IDS),
            language=cfg["language"],
            arabic_dialect=cfg["arabic_dialect"],
            style_examples=merged_style,
            fact_vault_text=fact_vault_text,
            banned_phrases=banned_phrases,
            target_parts=request.target_parts,
            pricing_map=request.pricing_map,
            register_pack=active_pack,
            workspace_glossary=ws_glossary,
            warmth_level=cfg["warmth_level"],
        )

    debug_ctx = None
    if request.include_debug:
        camp_ctx = build_platform_context_note(
            prof,
            persona,
            language=cfg["language"],
            arabic_dialect=cfg["arabic_dialect"],
            fact_vault_text=fact_vault_text,
            register_pack=active_pack,
            input_text=brief,
            workspace_glossary=ws_glossary,
            warmth_level=cfg["warmth_level"],
        )
        debug_ctx = build_debug_context(
            platform_id=prof.id,
            register_pack=active_pack,
            query_text=brief,
            workspace_glossary=ws_glossary,
            style_examples=merged_style,
            fact_vault_text=fact_vault_text,
            platform_context=camp_ctx,
            warmth_level=cfg["warmth_level"],
        )

    return CampaignResponse(
        plan=plan,
        workspace_id=ws.id,
        register_pack_id=cfg["register_pack_id"],
        warmth_level=cfg["warmth_level"]
        or (active_pack.warmth_level if active_pack else ""),
        markdown=export_campaign_markdown(plan),
        debug_context=debug_ctx,
    )


@dataclass
class CascadeRequest:
    """Typed parameters for parallel cross-platform cascade repurposing."""

    anchor_content: Union[str, List[str]]
    source_platform_id: str
    target_platform_ids: Sequence[str]
    original_concept: str = ""
    workspace_id: str = DEFAULT_WORKSPACE_ID
    persona_id: Optional[str] = None
    language: Optional[str] = None
    arabic_dialect: Optional[str] = None
    register_pack_id: Optional[str] = None
    warmth_level: Optional[str] = None
    voice_strategy: Optional[str] = None
    target_parts: int = 5
    model: Optional[str] = None
    adapter_key: Optional[str] = None
    extra_style_examples: Optional[Sequence[str]] = None
    pricing_map: Optional[Dict[str, ModelPricing]] = None
    generator_lm: Optional[dspy.LM] = None
    repurposer_module: Optional[CascadeRepurposerModule] = None
    include_debug: bool = False


class CascadeResponse(BaseModel):
    """Structured result of `cascade_repurpose`."""

    workspace_id: str
    source_platform_id: str
    register_pack_id: str = ""
    warmth_level: str = ""
    drafts: List[CascadeDraft] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    debug_context: Optional[Dict[str, Any]] = None


def cascade_repurpose(
    request: CascadeRequest,
    *,
    lm_factory: Optional[Callable[..., dspy.LM]] = None,
    repurposer_module_cls: Callable[[], CascadeRepurposerModule] = CascadeRepurposerModule,
    container: Optional[AppContainer] = None,
) -> CascadeResponse:
    """Repurpose an Anchor post into multiple target platforms concurrently."""
    c = resolve_container(container)
    ws = resolve_workspace(request.workspace_id, container=c)
    cfg = resolve_runtime_defaults(
        ws,
        platform_id=request.source_platform_id,
        persona_id=request.persona_id,
        language=request.language,
        arabic_dialect=request.arabic_dialect,
        register_pack_id=request.register_pack_id,
        warmth_level=request.warmth_level,
        voice_strategy=request.voice_strategy,
        model=request.model,
        adapter_key=request.adapter_key,
        container=c,
    )
    src_prof = get_platform_profile(request.source_platform_id)
    seen_targets: set[str] = set()
    targets: List[str] = []
    for pid in request.target_platform_ids:
        if (
            pid in PLATFORM_PROFILES
            and pid != src_prof.id
            and pid not in seen_targets
        ):
            seen_targets.add(pid)
            targets.append(pid)
    if not targets:
        raise ValueError(
            "Provide at least one valid target platform distinct from source_platform_id."
        )

    active_pack: Optional[RegisterPack] = cfg["register_pack"]
    facts = c.knowledge.list_facts(ws.id)
    ws_glossary = c.knowledge.list_glossary(ws.id)
    fact_vault_text, banned_phrases = format_fact_vault_for_prompt(facts)
    concept = (request.original_concept or "").strip() or (
        "\n\n".join(request.anchor_content)
        if isinstance(request.anchor_content, list)
        else str(request.anchor_content)
    )
    merged_style, _ = prepare_style_and_voice(
        workspace=ws,
        platform_id=targets[0] if len(targets) == 1 else src_prof.id,
        query_text=concept,
        voice_strategy=cfg["voice_strategy"],
        use_compiled_voice=cfg["use_compiled_voice"],
        extra_style_examples=request.extra_style_examples,
        register_pack=active_pack,
        container=c,
    )

    create_lm = lm_factory or c.create_lm
    gen_lm = request.generator_lm or create_lm(cfg["model"], use_cache=cfg["use_cache"])
    adapter = c.get_adapter(cfg["adapter_key"])
    mod = request.repurposer_module or repurposer_module_cls()

    snap = snapshot_lm_history(gen_lm)
    with dspy.context(lm=gen_lm, adapter=adapter, track_usage=True):
        drafts = mod(
            original_concept=concept,
            source_platform=src_prof,
            anchor_content=request.anchor_content,
            target_platform_ids=targets,
            persona=cfg["persona"],
            language=cfg["language"],
            arabic_dialect=cfg["arabic_dialect"],
            style_examples=merged_style,
            target_parts=request.target_parts,
            fact_vault_text=fact_vault_text,
            banned_phrases=banned_phrases,
            register_pack=active_pack,
            workspace_glossary=ws_glossary,
            warmth_level=cfg["warmth_level"],
        )
    usage = collect_lm_history_usage(
        snap,
        gen_lm,
        fallback_usage=mod.last_usage,
        pricing_map=request.pricing_map,
    )

    debug_ctx = None
    if request.include_debug:
        anchor_str = (
            "\n\n".join(request.anchor_content)
            if isinstance(request.anchor_content, list)
            else str(request.anchor_content)
        )
        query_ctx = f"{concept}\n{anchor_str}".strip()
        per_target_ctx = {
            pid: build_platform_context_note(
                get_platform_profile(pid),
                cfg["persona"],
                language=cfg["language"],
                arabic_dialect=cfg["arabic_dialect"],
                fact_vault_text=fact_vault_text,
                register_pack=active_pack,
                input_text=query_ctx,
                workspace_glossary=ws_glossary,
                warmth_level=cfg["warmth_level"],
            )
            for pid in targets
        }
        debug_ctx = build_debug_context(
            platform_id=src_prof.id,
            register_pack=active_pack,
            query_text=query_ctx,
            workspace_glossary=ws_glossary,
            style_examples=merged_style,
            fact_vault_text=fact_vault_text,
            platform_context="\n\n".join(
                f"--- {pid} ---\n{txt}" for pid, txt in per_target_ctx.items()
            ),
            warmth_level=cfg["warmth_level"],
            platform_contexts_by_target=per_target_ctx,
        )

    return CascadeResponse(
        workspace_id=ws.id,
        source_platform_id=src_prof.id,
        register_pack_id=cfg["register_pack_id"],
        warmth_level=cfg["warmth_level"]
        or (active_pack.warmth_level if active_pack else ""),
        drafts=drafts,
        usage=usage,
        debug_context=debug_ctx,
    )
