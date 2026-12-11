"""
Pydantic v2 data models for single tweet, surgical thread, token tracking, and GEPA profiles (v7).
"""

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field, field_validator
from constants import MIN_SCORE, MAX_SCORE


class TokenUsage(BaseModel):
    """Aggregated LM token consumption from LM history / DSPy track_usage."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    cached_calls: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            calls=self.calls + other.calls,
            cached_calls=self.cached_calls + other.cached_calls,
        )

    def formatted_summary(self) -> str:
        base = f"{self.total_tokens:,} ({self.prompt_tokens:,} in / {self.completion_tokens:,} out)"
        if self.cached_calls > 0:
            return f"{base} • {self.cached_calls} cached"
        return base


class CompiledProfileInfo(BaseModel):
    """Metadata describing a GEPA-compiled voice profile on disk."""

    mode: str
    path: str
    exists: bool = False
    saved_at: str = ""
    num_examples: int = 0
    reflection_model: str = ""
    generator_model: str = ""
    adapter_used: str = "xml"
    budget_calls: int = 0
    learned_instructions: str = ""


class CategoryConfig(BaseModel):
    """Weighted evaluation category definition."""

    name: str = Field(..., min_length=1)
    description: str = Field(default="")
    weight: float = Field(default=1.0, ge=0.1, le=5.0)

    def formatted_label(self) -> str:
        if self.description:
            return f"{self.name} (weight {self.weight:.1f}): {self.description}"
        return f"{self.name} (weight {self.weight:.1f})"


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
            raise ValueError(f"Score {value} must be an integer between {MIN_SCORE} and {MAX_SCORE}")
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
        description="0-based index of the weakest tweet or transition in a thread",
    )
    weakest_tweet_critique: Optional[str] = Field(
        default=None,
        description="Actionable critique explaining why that specific tweet is weakest",
    )

    @field_validator("evaluations")
    @classmethod
    def validate_evaluations(cls, evals: List[CategoryEvaluation]) -> List[CategoryEvaluation]:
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
                return sum(ev.score * w for ev, w in zip(self.evaluations, self.weights)) / total_weight
        return self.average_score()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, EvaluationResult):
            return NotImplemented
        return self.weighted_score() > other.weighted_score()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EvaluationResult):
            return NotImplemented
        return abs(self.weighted_score() - other.weighted_score()) < 1e-9


class ThreadBeat(BaseModel):
    """Structural plan for a single tweet inside a thread."""

    index: int = Field(ge=0)
    role: Literal["hook", "body", "transition", "payoff"]
    key_point: str = Field(description="The single focused idea this tweet communicates")
    transition_goal: str = Field(
        description="How the end of this tweet pulls the reader into the next tweet (or closes on payoff)"
    )


class TweetThread(BaseModel):
    """Structured thread representation."""

    beats: List[ThreadBeat]
    tweets: List[str]

    @field_validator("tweets")
    @classmethod
    def validate_tweets(cls, tweets: List[str]) -> List[str]:
        cleaned = [t.strip() for t in tweets if t and t.strip()]
        if len(cleaned) < 2:
            raise ValueError("Thread must contain at least 2 non-empty tweets")
        return cleaned


class FailedAttempt(BaseModel):
    """Memory record of a rejected attempt so the generator avoids repeating mistakes."""

    iteration: int
    content_preview: str
    score: float
    key_critique: str


class OptimizationStepResult(BaseModel):
    """Unified yield payload for both Single Tweet and Thread optimizers."""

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


class OptimizationRecord(BaseModel):
    """Persisted record of a completed optimization run."""

    timestamp: str
    mode: Literal["single", "thread"]
    input_text: str
    best_output: Union[str, List[str]]
    best_score: float
    iterations_run: int
    generator_model: str
    evaluator_model: str
    categories: List[str]
    total_tokens: int = 0
    adapter_used: str = "xml"
    used_compiled_voice: bool = False
