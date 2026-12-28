"""
Pydantic v2 data models for multi-platform content optimization, smart routing,
parallel cascade repurposing, token tracking, and GEPA profiles (v8).
"""

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator

from post_optimizer.constants import MAX_SCORE, MIN_SCORE


class ModelPricing(BaseModel):
    """Per-token USD pricing from OpenRouter catalog."""

    prompt_per_token: float = 0.0
    completion_per_token: float = 0.0
    is_free: bool = False


class TokenUsage(BaseModel):
    """Aggregated LM token consumption and USD cost from isolated LM history / track_usage."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    cached_calls: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            calls=self.calls + other.calls,
            cached_calls=self.cached_calls + other.cached_calls,
            cost_usd=round(self.cost_usd + other.cost_usd, 8),
        )

    def formatted_summary(self) -> str:
        base = f"{self.total_tokens:,} ({self.prompt_tokens:,} in / {self.completion_tokens:,} out)"
        extras: List[str] = []
        if self.cost_usd > 0:
            extras.append(f"${self.cost_usd:.4f}")
        if self.cached_calls > 0:
            extras.append(f"{self.cached_calls} cached")
        if extras:
            return f"{base} • " + " • ".join(extras)
        return base


class CompiledProfileInfo(BaseModel):
    """Metadata describing a GEPA-compiled voice profile on disk."""

    mode: str
    path: str
    exists: bool = False
    saved_at: str = ""
    num_examples: int = 0
    val_examples: int = 0
    eval_split_label: str = "Train Score"
    reflection_model: str = ""
    generator_model: str = ""
    adapter_used: str = "xml"
    budget_calls: int = 0
    learned_instructions: str = ""
    baseline_val_score: Optional[float] = None
    best_val_score: Optional[float] = None
    candidates_explored: int = 0


class VoiceNudgeStatus(BaseModel):
    """Status indicating whether enough new real winners accumulated to refresh a voice profile."""

    workspace_id: str
    platform_id: str
    total_winners: int = 0
    last_trained_count: int = 0
    new_winners_since_train: int = 0
    threshold: int = 5
    should_nudge: bool = False


class VoiceStrategyMetrics(BaseModel):
    """Holdout evaluation metrics for a single voice-learning strategy."""

    strategy: str
    holdout_score: float
    voice_alignment_score: float
    language_preserved_rate: float
    persona_preserved_rate: float
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    quality_per_dollar: float = 0.0


class VoiceABBenchmarkResult(BaseModel):
    """Comparison of Baseline vs Dynamic Few-Shot vs Fixed GEPA on a held-out test split."""

    platform_id: str
    train_count: int
    holdout_count: int
    baseline: VoiceStrategyMetrics
    dynamic_few_shot: VoiceStrategyMetrics
    fixed_gepa: VoiceStrategyMetrics
    recommended_strategy: str
    reasoning: str


class CategoryConfig(BaseModel):
    """Weighted evaluation category definition."""

    name: str = Field(..., min_length=1)
    description: str = Field(default="")
    weight: float = Field(default=1.0, ge=0.1, le=5.0)

    def formatted_label(self) -> str:
        if self.description:
            return f"{self.name} (weight {self.weight:.1f}): {self.description}"
        return f"{self.name} (weight {self.weight:.1f})"


class PlatformProfile(BaseModel):
    """Defines structural constraints, fold rules, and defaults for a social platform."""

    id: str
    name: str
    short_label: str
    icon: str
    kind: Literal["single", "multi"] = "single"
    item_label: str = "Post"  # e.g., "Tweet", "Post", "Slide", "Caption"
    max_chars: int = 280
    ideal_min_chars: int = 80
    ideal_max_chars: int = 260
    hook_fold_chars: Optional[int] = None  # e.g., 210 for LinkedIn, 125 for Instagram
    counts_urls_as_23: bool = False
    default_parts: int = 5
    formatting_rules: str = ""
    default_categories: List[CategoryConfig] = Field(default_factory=list)


class PersonaPreset(BaseModel):
    """Voice and goal preset so both technical creators and local businesses get great defaults."""

    id: str
    label: str
    description: str
    voice_guidance: str
    cta_style: str


class DialectPreset(BaseModel):
    """Granular Arabic dialect preset injected when generating Arabic output."""

    id: str
    label: str
    description: str
    guidance: str


class WarmthPreset(BaseModel):
    """One stop on the 4-level Warmth / Register Dial controlling reader distance."""

    id: Literal["formal_calm", "white_arabic", "educated_egyptian", "warm_brand"]
    label: str
    short_label: str
    description: str
    guidance: str
    recommended_pack_id: str = ""
    recommended_dialect: str = "professional_modern"


class SteeringPreset(BaseModel):
    """One-click surgical steering control applied to an existing winning post."""

    id: str
    label: str
    instruction: str
    lock_first_line: bool = False
    force_language: Optional[str] = None
    force_dialect: Optional[str] = None


class PairwiseMatchup(BaseModel):
    """Record of one head-to-head pairwise comparison between two candidates."""

    candidate_a_label: str
    candidate_b_label: str
    winner: Literal["A", "B"]
    reasoning: str


class PairwiseRunResult(BaseModel):
    """Output of the Fast 3-Angle -> Hard Gate -> Pairwise Tournament workflow."""

    best_content: str
    winner_index: int = 0
    candidates: List[Dict[str, str]] = Field(default_factory=list)
    matchups: List[PairwiseMatchup] = Field(default_factory=list)
    evaluation: Optional["EvaluationResult"] = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    generator_inputs: Dict[str, Any] = Field(default_factory=dict)
    evaluator_inputs: Dict[str, Any] = Field(default_factory=dict)


class SteerResult(BaseModel):
    """Output of a single surgical steering pass (including deterministic Lock Hook)."""

    content: str
    instruction_applied: str
    locked_prefix: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)


class RouteRecommendation(BaseModel):
    """Output of Smart Content Router suggesting Anchor & Cascade platforms."""

    recommended_anchor: str
    recommended_cascade: List[str] = Field(default_factory=list)
    suggested_parts: int = 5
    reasoning: str = ""


class ValidationResult(BaseModel):
    """Deterministic constraint check result from PostValidator."""

    is_valid: bool
    effective_length: int = 0
    max_chars: int = 280
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)

    def feedback_line(self) -> str:
        parts = list(self.errors) + list(self.warnings)
        return " | ".join(parts) if parts else "Valid."


class CascadeDraft(BaseModel):
    """A single platform-adapted draft generated via Parallel Cascade."""

    platform_id: str
    platform_label: str
    kind: Literal["single", "multi"] = "single"
    content: Union[str, List[str]] = ""
    visual_suggestion: str = ""
    language: str = "auto"
    char_info: str = ""
    error: Optional[str] = None


class CategoryEvaluation(BaseModel):
    """Evaluation details for a single category."""

    category: str = Field(description="The exact evaluation category name")
    reasoning: str = Field(description="Concrete explanation for the score")
    score: int = Field(
        description=f"Integer score ({MIN_SCORE}-{MAX_SCORE})",
        ge=MIN_SCORE,
        le=MAX_SCORE,
    )

    @field_validator("score")
    @classmethod
    def validate_score(cls, value: int) -> int:
        if not isinstance(value, int) or not (MIN_SCORE <= value <= MAX_SCORE):
            raise ValueError(
                f"Score {value} must be an integer between {MIN_SCORE} and {MAX_SCORE}"
            )
        return value


class EvaluationResult(BaseModel):
    """Aggregated evaluation across categories with weighted scoring."""

    evaluations: List[CategoryEvaluation] = Field(
        description="List of category evaluations with reasoning and scores"
    )
    weights: Optional[List[float]] = Field(
        default=None,
        description="Optional per-category weights matching evaluations order",
    )
    weakest_tweet_index: Optional[int] = Field(
        default=None,
        description="0-based index of the weakest item or transition in a multi-part post",
    )
    weakest_tweet_critique: Optional[str] = Field(
        default=None,
        description="Actionable critique explaining why that specific item is weakest",
    )

    @field_validator("evaluations")
    @classmethod
    def validate_evaluations(
        cls, evals: List[CategoryEvaluation]
    ) -> List[CategoryEvaluation]:
        if not evals:
            raise ValueError("Must have at least one category evaluation")
        return evals

    @property
    def category_scores(self) -> List[int]:
        return [ev.score for ev in self.evaluations]

    def total_score(self) -> float:
        return float(sum(ev.score for ev in self.evaluations))

    def average_score(self) -> float:
        return self.total_score() / len(self.evaluations)

    def weighted_score(self) -> float:
        if self.weights and len(self.weights) == len(self.evaluations):
            total_weight = sum(self.weights)
            if total_weight > 0:
                return (
                    sum(ev.score * w for ev, w in zip(self.evaluations, self.weights))
                    / total_weight
                )
        return self.average_score()


class ThreadBeat(BaseModel):
    """Structural plan for a single tweet or carousel slide inside a multi-part post."""

    index: int = Field(ge=0)
    role: Literal["hook", "body", "transition", "payoff"]
    key_point: str = Field(description="The single focused idea this part communicates")
    transition_goal: str = Field(
        description="How the end of this part pulls the reader into the next part (or closes on payoff)"
    )


class FailedAttempt(BaseModel):
    """Memory record of a rejected attempt so the generator avoids repeating mistakes."""

    iteration: int
    content_preview: str
    score: float
    key_critique: str


class OptimizationStepResult(BaseModel):
    """Unified yield payload for both Single and Multi-Part (Thread/Carousel) optimizers."""

    iteration: int
    best_content: Union[str, List[str]]
    candidate_content: Union[str, List[str]]
    evaluation: EvaluationResult
    is_improvement: bool
    is_baseline: bool = False
    patience_counter: int = 0
    temperature_used: float = 0.7
    target_tweet_index: Optional[int] = None
    step_usage: TokenUsage = Field(default_factory=TokenUsage)
    parallel_candidates: List[Dict[str, str]] = Field(default_factory=list)
    generator_inputs: Dict[str, Any] = Field(default_factory=dict)
    evaluator_inputs: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class OptimizationOutcome(BaseModel):
    """Unified execution outcome returned by every `ContentOptimizer` implementation (LSP)."""

    best_content: Union[str, List[str]] = ""
    evaluation: Optional[EvaluationResult] = None
    scores_history: List[EvaluationResult] = Field(default_factory=list)
    iterations_run: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    candidates: List[Dict[str, str]] = Field(default_factory=list)
    winner_index: int = 0
    matchups: List[PairwiseMatchup] = Field(default_factory=list)
    generator_inputs: Dict[str, Any] = Field(default_factory=dict)
    evaluator_inputs: Dict[str, Any] = Field(default_factory=dict)
    early_stopped: bool = False
    error_count: int = 0
    last_error: str = ""
    execution_mode: Literal["single_shot", "iterative"] = "iterative"
    strategy_label: str = ""


class OptimizationRecord(BaseModel):
    """Persisted record of a completed optimization run (SQLite + legacy JSON compatible)."""

    id: Optional[int] = None
    workspace_id: str = "default"
    timestamp: str
    mode: str = "single"  # legacy 'single'/'thread' or platform_id like 'linkedin_post'
    platform_id: str = "x_single"
    input_text: str
    best_output: Union[str, List[str]]
    human_final_output: Optional[Union[str, List[str]]] = None
    outcome_tag: Optional[str] = None
    best_score: float
    iterations_run: int
    generator_model: str
    evaluator_model: str
    categories: List[str]
    total_tokens: int = 0
    cost_usd: float = 0.0
    adapter_used: str = "xml"
    used_compiled_voice: bool = False


class Workspace(BaseModel):
    """Isolated brand/client workspace stored in SQLite."""

    id: str
    name: str
    active_platforms: List[str] = Field(default_factory=list)
    default_persona: str = "tech_practitioner"
    default_dialect: str = "professional_modern"
    default_register_pack: str = ""
    created_at: str = ""


class FactVaultEntry(BaseModel):
    """Factual brand grounding item and banned phrases stored per workspace."""

    id: Optional[int] = None
    workspace_id: str = "default"
    category: str
    content: str
    banned_phrases: List[str] = Field(default_factory=list)
    updated_at: str = ""


class CascadeOutputRecord(BaseModel):
    """Persisted Cascade output linked to a parent run in SQLite."""

    id: Optional[int] = None
    run_id: int
    target_platform_id: str
    content: Union[str, List[str]] = ""
    visual_idea: str = ""
    error_text: Optional[str] = None


class VoiceProfileRecord(BaseModel):
    """Persisted voice profile metadata stored in SQLite per workspace/platform."""

    id: Optional[int] = None
    workspace_id: str = "default"
    platform_id: str
    dialect: str = "professional_modern"
    strategy: str = "gepa"
    artifact_path: str
    val_metrics: Dict[str, Any] = Field(default_factory=dict)
    trained_on_count: int = 0
    updated_at: str = ""


class MigrationReport(BaseModel):
    """Structured outcome returned by one-time JSON -> SQLite migration."""

    migrated: bool = False
    already_migrated: bool = False
    db_path: str = ""
    backup_dir: Optional[str] = None
    backed_up_files: List[str] = Field(default_factory=list)
    workspaces_count: int = 0
    rubrics_count: int = 0
    runs_count: int = 0
    input_history_count: int = 0
    voice_profiles_count: int = 0
    warnings: List[str] = Field(default_factory=list)


class IngestedFactCandidate(BaseModel):
    """Automatically extracted factual item ready to inspect & save into Fact Vault."""

    category: str = "Product & Features"
    content: str


class IngestResult(BaseModel):
    """Normalized content and extracted facts produced by Zero-Friction Content Ingest."""

    source_type: Literal["article", "github", "youtube", "markdown", "obsidian", "pdf", "text"]
    source_ref: str
    title: str = ""
    raw_text: str = ""
    summary: str = ""
    tags: List[str] = Field(default_factory=list)
    extracted_facts: List[IngestedFactCandidate] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)


class CampaignAnglePreset(BaseModel):
    """Definition of one strategic weekly publishing angle."""

    id: str
    label: str
    arabic_label: str
    day_suggestion: str
    objective: str
    prompt_guidance: str


class CampaignPostItem(BaseModel):
    """Single generated post inside a weekly Multi-Angle Campaign."""

    angle_id: str
    angle_label: str
    day_suggestion: str = ""
    platform_id: str
    kind: Literal["single", "multi"] = "single"
    content: Union[str, List[str]] = ""
    hook_preview: str = ""
    char_info: str = ""
    visual_suggestion: str = ""
    error: Optional[str] = None


class CampaignPlan(BaseModel):
    """Complete multi-angle weekly campaign generated from a single source brief."""

    source_brief: str
    platform_id: str
    language: str = "auto"
    arabic_dialect: str = "professional_modern"
    posts: List[CampaignPostItem] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    created_at: str = ""


class GlossaryEntry(BaseModel):
    """Preferred term / code-switching rule with priority and inflection variants (Phase 4)."""

    id: Optional[int] = None
    workspace_id: str = "default"
    source: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    variants: List[str] = Field(default_factory=list)
    kind: Literal["keep_english", "prefer_arabic", "brand_term"] = "prefer_arabic"
    priority: int = Field(default=70, ge=1, le=100)
    updated_at: str = ""


class SeedCorpusPair(BaseModel):
    """Reference (raw_idea -> authentic_output) exemplar bundled in a Register Pack."""

    input_text: str = Field(..., min_length=1)
    output_text: str = Field(..., min_length=1)
    platform_id: Optional[str] = None
    tags: List[str] = Field(default_factory=list)


class DriftRulesConfig(BaseModel):
    """Zero-cost Anti-Bot and Formal-Drift detection rules attached to a Register Pack."""

    anti_bot_patterns: List[str] = Field(default_factory=list)
    formal_drift_markers: List[str] = Field(default_factory=list)
    formal_drift_threshold: int = Field(default=2, ge=1, le=10)
    over_colloquial_markers: List[str] = Field(default_factory=list)
    anglicism_warnings: List[str] = Field(default_factory=list)
    enable_ngram_signal: bool = True
    min_arabic_chars_for_ngram: int = Field(default=120, ge=40, le=1000)


class RegisterPack(BaseModel):
    """Pluggable Dialect & Register Pack separating linguistic policy, corpus, glossary, and drift rules from code."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    dialect: str = "egyptian_colloquial"
    domain: str = "general"
    warmth_level: Literal[
        "formal_calm",
        "white_arabic",
        "educated_egyptian",
        "warm_brand",
    ] = "educated_egyptian"
    description: str = ""
    style_rules: List[str] = Field(default_factory=list)
    platform_register_shifts: Dict[str, str] = Field(default_factory=dict)
    code_switching_policy: str = ""
    seed_corpus: List[SeedCorpusPair] = Field(default_factory=list)
    glossary: List[GlossaryEntry] = Field(default_factory=list)
    drift_rules: DriftRulesConfig = Field(default_factory=DriftRulesConfig)


class DriftReport(BaseModel):
    """Structured result from the zero-cost Hybrid Anti-Bot & Formal-Drift Gate (Phase 4.4)."""

    is_clean: bool = True
    anti_bot_matches: List[str] = Field(default_factory=list)
    formal_drift_matches: List[str] = Field(default_factory=list)
    formal_drift_count: int = 0
    over_colloquial_matches: List[str] = Field(default_factory=list)
    anglicism_matches: List[str] = Field(default_factory=list)
    arabic_char_count: int = 0
    ngram_applied: bool = False
    egyptian_prob: Optional[float] = None
    ngram_margin: Optional[float] = None
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    repair_hint: str = ""
    highlighted_spans: List[str] = Field(default_factory=list)


class PersonalPackExtractionResult(BaseModel):
    """Structured outcome of extracting a Personal Dialect Pack from 3–10 user sample posts."""

    pack: RegisterPack
    saved_path: str = ""
    samples_count: int = 0
    used_ai: bool = False
    detected_dialect: str = ""
    detected_warmth: str = ""
    bound_workspace_id: str = ""
    warnings: List[str] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
