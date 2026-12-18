"""
Platform-aware Single-Post and Multi-Part evaluators with name-first category alignment.
"""

import re
from typing import List, Optional, Sequence, Union

import dspy

from post_optimizer.constants import (
    ERROR_EVALUATION,
    EVALUATOR_MAX_RETRIES,
    MAX_SCORE,
    MIN_SCORE,
)
from post_optimizer.helpers import (
    extract_prediction_usage,
    format_categories_for_prompt,
    format_thread_for_prompt,
    normalize_categories,
)
from post_optimizer.models import (
    CategoryConfig,
    CategoryEvaluation,
    EvaluationResult,
    TokenUsage,
)


def _normalize_cat_key(name: str) -> str:
    s = (name or "").strip().lower()
    s = re.sub(r"^\d+[.)]\s*", "", s)
    s = re.sub(r"\s*\(weight\s+[\d.]+\).*$", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def align_category_evaluations(
    cat_configs: List[CategoryConfig],
    raw_evals: Sequence[CategoryEvaluation],
) -> List[CategoryEvaluation]:
    """Match returned evaluations by normalized category name first, falling back to position."""
    if not raw_evals or len(raw_evals) != len(cat_configs):
        raise ValueError(
            f"Expected {len(cat_configs)} category evaluations, got {len(raw_evals) if raw_evals else 0}"
        )

    unused_indices = list(range(len(raw_evals)))
    matched: List[Optional[CategoryEvaluation]] = [None] * len(cat_configs)

    for cfg_idx, cat in enumerate(cat_configs):
        target_key = _normalize_cat_key(cat.name)
        for raw_idx in list(unused_indices):
            ev_key = _normalize_cat_key(getattr(raw_evals[raw_idx], "category", ""))
            if ev_key and ev_key == target_key:
                matched[cfg_idx] = raw_evals[raw_idx]
                unused_indices.remove(raw_idx)
                break

    for cfg_idx, cat in enumerate(cat_configs):
        if matched[cfg_idx] is not None:
            continue
        target_key = _normalize_cat_key(cat.name)
        for raw_idx in list(unused_indices):
            ev_key = _normalize_cat_key(getattr(raw_evals[raw_idx], "category", ""))
            if ev_key and (ev_key in target_key or target_key in ev_key):
                matched[cfg_idx] = raw_evals[raw_idx]
                unused_indices.remove(raw_idx)
                break

    for cfg_idx in range(len(cat_configs)):
        if matched[cfg_idx] is None and unused_indices:
            raw_idx = unused_indices.pop(0)
            matched[cfg_idx] = raw_evals[raw_idx]

    validated: List[CategoryEvaluation] = []
    for cat, ev in zip(cat_configs, matched):
        assert ev is not None
        score = max(MIN_SCORE, min(MAX_SCORE, int(ev.score)))
        reasoning = (ev.reasoning or "").strip() or "No reasoning provided."
        validated.append(
            CategoryEvaluation(
                category=cat.name,
                reasoning=reasoning,
                score=score,
            )
        )
    return validated


class TweetEvaluator(dspy.Signature):
    """Critically evaluate tweet_text against each numbered category for the target platform
    described in platform_context. Compare fairly against current_best_tweet when provided,
    ensure semantic fidelity to original_text, enforce language and persona compliance,
    penalize generic AI phrasing, and return one CategoryEvaluation per category in order.
    Do NOT penalize a candidate for keeping the same core message/facts as original_text or
    current_best_tweet; score it strictly on how clearly, punchily, and naturally it expresses them."""

    original_text: str = dspy.InputField(
        desc="Original input concept that started optimization"
    )
    current_best_tweet: str = dspy.InputField(
        desc="Current best post for reference (empty on baseline/first evaluation)"
    )
    tweet_text: str = dspy.InputField(desc="Candidate post to evaluate")
    categories: List[str] = dspy.InputField(
        desc="Exact numbered list of evaluation categories"
    )
    platform_context: str = dspy.InputField(
        desc="Target platform rules, char/fold limits, persona, and required output language"
    )
    evaluations: List[CategoryEvaluation] = dspy.OutputField(
        desc=f"Exactly one CategoryEvaluation per input category in order, with concrete reasoning and integer score ({MIN_SCORE}-{MAX_SCORE})"
    )


class ThreadEvaluator(dspy.Signature):
    """Evaluate a complete multi-part post (X Thread or Instagram Carousel) across the numbered
    categories for the target platform described in platform_context, checking hook strength,
    part-to-part transitions, pacing, persona/language fidelity, and payoff.
    Identify the SINGLE weakest part (0-based weakest_tweet_index) and give an actionable
    critique so the next iteration can surgically improve only that part."""

    original_text: str = dspy.InputField(desc="Original source concept")
    current_best_thread: str = dspy.InputField(
        desc="Current best multi-part post for reference (empty on initial eval)"
    )
    candidate_thread: str = dspy.InputField(
        desc="Formatted candidate with [Part 1/N] markers"
    )
    tweet_count: int = dspy.InputField(
        desc="Total number of parts in candidate_thread (valid indices: 0 to tweet_count-1)"
    )
    categories: List[str] = dspy.InputField(
        desc="Exact numbered list of evaluation categories"
    )
    platform_context: str = dspy.InputField(
        desc="Target platform rules, char limits, persona, and required output language"
    )
    evaluations: List[CategoryEvaluation] = dspy.OutputField(
        desc=f"Exactly one CategoryEvaluation per input category in order, score ({MIN_SCORE}-{MAX_SCORE})"
    )
    weakest_tweet_index: int = dspy.OutputField(
        desc="0-based index of the single weakest part or broken transition"
    )
    weakest_tweet_critique: str = dspy.OutputField(
        desc=(
            "Concrete, actionable instruction on how to improve that specific part and its transition. "
            "Never ask the writer to invent facts, numbers, or anecdotes not present in original_text; "
            "critique only wording, structure, punchiness, and transitions."
        )
    )


class TweetEvaluatorModule(dspy.Module):
    """Deterministic, platform-aware weighted structured evaluation with name-first alignment."""

    def __init__(self, max_retries: int = EVALUATOR_MAX_RETRIES):
        super().__init__()
        self.evaluate = dspy.ChainOfThought(TweetEvaluator)
        self.max_retries = max_retries
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        tweet_text: str,
        categories: Sequence[Union[CategoryConfig, str]],
        original_text: str = "",
        current_best_tweet: str = "",
        platform_context: str = "",
    ) -> EvaluationResult:
        self.last_usage = TokenUsage()
        cat_configs = normalize_categories(categories)
        formatted_cats = format_categories_for_prompt(cat_configs)
        weights = [cat.weight for cat in cat_configs]
        effective_ctx = (
            platform_context.strip()
            or "Evaluate clarity, authenticity, and value for the target social post."
        )

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                if attempt > 0 and dspy.settings.lm is not None:
                    retry_lm = dspy.settings.lm.copy(
                        temperature=0.2, rollout_id=attempt
                    )
                    with dspy.context(lm=retry_lm):
                        result = self.evaluate(
                            original_text=original_text,
                            current_best_tweet=current_best_tweet,
                            tweet_text=tweet_text,
                            categories=formatted_cats,
                            platform_context=effective_ctx,
                        )
                else:
                    result = self.evaluate(
                        original_text=original_text,
                        current_best_tweet=current_best_tweet,
                        tweet_text=tweet_text,
                        categories=formatted_cats,
                        platform_context=effective_ctx,
                    )

                self.last_usage = self.last_usage + extract_prediction_usage(result)
                validated = align_category_evaluations(cat_configs, result.evaluations)
                return EvaluationResult(evaluations=validated, weights=weights)
            except Exception as e:
                last_error = e

        raise RuntimeError(
            f"{ERROR_EVALUATION} after {self.max_retries + 1} attempts: {last_error}"
        )


class ThreadEvaluatorModule(dspy.Module):
    """Platform-aware multi-part evaluator with name-first category alignment."""

    def __init__(self, max_retries: int = EVALUATOR_MAX_RETRIES):
        super().__init__()
        self.evaluate = dspy.ChainOfThought(ThreadEvaluator)
        self.max_retries = max_retries
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        candidate_thread: List[str],
        categories: Sequence[Union[CategoryConfig, str]],
        original_text: str = "",
        current_best_thread: Optional[List[str]] = None,
        item_label: str = "Part",
        platform_context: str = "",
    ) -> EvaluationResult:
        self.last_usage = TokenUsage()
        cat_configs = normalize_categories(categories)
        formatted_cats = format_categories_for_prompt(cat_configs)
        weights = [cat.weight for cat in cat_configs]
        tweet_count = len(candidate_thread)

        formatted_candidate = format_thread_for_prompt(
            candidate_thread, item_label=item_label
        )
        formatted_best = (
            format_thread_for_prompt(current_best_thread, item_label=item_label)
            if current_best_thread
            else ""
        )
        effective_ctx = (
            platform_context.strip()
            or "Evaluate hook strength, transitions, pacing, and payoff for this multi-part post."
        )

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                if attempt > 0 and dspy.settings.lm is not None:
                    retry_lm = dspy.settings.lm.copy(
                        temperature=0.2, rollout_id=attempt
                    )
                    with dspy.context(lm=retry_lm):
                        result = self.evaluate(
                            original_text=original_text,
                            current_best_thread=formatted_best,
                            candidate_thread=formatted_candidate,
                            tweet_count=tweet_count,
                            categories=formatted_cats,
                            platform_context=effective_ctx,
                        )
                else:
                    result = self.evaluate(
                        original_text=original_text,
                        current_best_thread=formatted_best,
                        candidate_thread=formatted_candidate,
                        tweet_count=tweet_count,
                        categories=formatted_cats,
                        platform_context=effective_ctx,
                    )

                self.last_usage = self.last_usage + extract_prediction_usage(result)
                validated = align_category_evaluations(cat_configs, result.evaluations)

                raw_idx = int(getattr(result, "weakest_tweet_index", 0))
                clamped_idx = max(0, min(tweet_count - 1, raw_idx))
                critique = (getattr(result, "weakest_tweet_critique", "") or "").strip()

                return EvaluationResult(
                    evaluations=validated,
                    weights=weights,
                    weakest_tweet_index=clamped_idx,
                    weakest_tweet_critique=critique
                    or "Strengthen clarity and transition flow.",
                )
            except Exception as e:
                last_error = e

        raise RuntimeError(
            f"Multi-part evaluation failed after {self.max_retries + 1} attempts: {last_error}"
        )
