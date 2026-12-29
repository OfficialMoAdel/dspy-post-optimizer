"""
Unified `ContentOptimizer` contract (LSP) and boundary adapter for external/test optimizer stubs.
Eliminates `isinstance` / `hasattr` branching across services and UI controllers.
"""

from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, Union

from post_optimizer.models import (
    EvaluationResult,
    OptimizationOutcome,
    OptimizationStepResult,
    PairwiseRunResult,
    TokenUsage,
)

PAIRWISE_STRATEGY = "pairwise_3_angle_tournament"


class ContentOptimizer(Protocol):
    """Unified optimizer contract implemented by Pairwise, HillClimbing, and SurgicalThread optimizers."""

    def execute(
        self,
        input_text: str,
        *,
        on_step: Optional[Callable[[OptimizationStepResult], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> OptimizationOutcome: ...


def outcome_from_pairwise_result(res: PairwiseRunResult) -> OptimizationOutcome:
    """Convert a `PairwiseRunResult` into the unified `OptimizationOutcome` model."""
    is_pairwise = bool(res.candidates) or (
        (res.generator_inputs or {}).get("strategy") == PAIRWISE_STRATEGY
    )
    return OptimizationOutcome(
        best_content=res.best_content,
        evaluation=res.evaluation,
        scores_history=[res.evaluation] if res.evaluation is not None else [],
        iterations_run=1,
        usage=res.usage,
        candidates=list(res.candidates or []),
        winner_index=int(res.winner_index),
        matchups=list(res.matchups or []),
        generator_inputs=dict(res.generator_inputs or {}),
        evaluator_inputs=dict(res.evaluator_inputs or {}),
        early_stopped=False,
        error_count=0,
        last_error="",
        execution_mode="single_shot",
        strategy_label="Pairwise 3-Angle" if is_pairwise else "Single-Shot",
    )


def execute_iterative_steps(
    steps: Iterator[OptimizationStepResult],
    *,
    patience: Optional[int] = None,
    on_step: Optional[Callable[[OptimizationStepResult], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> OptimizationOutcome:
    """Consume an iterative `optimize()` step stream into a unified `OptimizationOutcome`."""
    best_content: Union[str, List[str]] = ""
    best_eval: Optional[EvaluationResult] = None
    scores_history: List[EvaluationResult] = []
    iterations_run = 0
    agg_usage = TokenUsage()
    candidates: List[Dict[str, str]] = []
    generator_inputs: Dict[str, Any] = {}
    evaluator_inputs: Dict[str, Any] = {}
    early_stopped = False
    error_count = 0
    last_error = ""

    for step in steps:
        agg_usage = agg_usage + step.step_usage
        iterations_run = step.iteration
        best_content = step.best_content
        if step.generator_inputs:
            generator_inputs = dict(step.generator_inputs)
        if step.evaluator_inputs:
            evaluator_inputs = dict(step.evaluator_inputs)
        if step.parallel_candidates:
            candidates = list(step.parallel_candidates)

        if step.error:
            error_count += 1
            last_error = step.error
        else:
            if step.is_improvement or best_eval is None:
                best_eval = step.evaluation
            scores_history.append(step.evaluation)

        if patience is not None and patience > 0 and step.patience_counter >= patience:
            early_stopped = True

        if on_step is not None:
            on_step(step)

        if should_stop is not None and should_stop():
            early_stopped = True
            break

    return OptimizationOutcome(
        best_content=best_content,
        evaluation=best_eval,
        scores_history=scores_history,
        iterations_run=iterations_run,
        usage=agg_usage,
        candidates=candidates,
        winner_index=0,
        matchups=[],
        generator_inputs=generator_inputs,
        evaluator_inputs=evaluator_inputs,
        early_stopped=early_stopped,
        error_count=error_count,
        last_error=last_error,
        execution_mode="iterative",
        strategy_label="Iterative",
    )


class _RunOptimizerAdapter:
    """Boundary adapter wrapping a `.run(input_text) -> PairwiseRunResult` stub."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def execute(
        self,
        input_text: str,
        *,
        on_step: Optional[Callable[[OptimizationStepResult], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> OptimizationOutcome:
        _ = on_step, on_token, should_stop
        had_status = hasattr(self._inner, "on_status")
        prev_status = getattr(self._inner, "on_status", None) if had_status else None
        if on_status is not None and had_status:
            self._inner.on_status = on_status
        try:
            res = self._inner.run(input_text)
        finally:
            if on_status is not None and had_status:
                self._inner.on_status = prev_status
        return outcome_from_pairwise_result(res)


class _IterativeOptimizerAdapter:
    """Boundary adapter wrapping an `.optimize(input_text) -> Iterator[OptimizationStepResult]` stub."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def execute(
        self,
        input_text: str,
        *,
        on_step: Optional[Callable[[OptimizationStepResult], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> OptimizationOutcome:
        had_status = hasattr(self._inner, "on_status")
        had_stream = hasattr(self._inner, "on_stream_chunk")
        prev_status = getattr(self._inner, "on_status", None) if had_status else None
        prev_stream = getattr(self._inner, "on_stream_chunk", None) if had_stream else None
        if on_status is not None and had_status:
            self._inner.on_status = on_status
        if on_token is not None and had_stream:
            self._inner.on_stream_chunk = on_token
        try:
            patience = getattr(self._inner, "patience", None)
            return execute_iterative_steps(
                self._inner.optimize(input_text),
                patience=patience,
                on_step=on_step,
                should_stop=should_stop,
            )
        finally:
            if on_status is not None and had_status:
                self._inner.on_status = prev_status
            if on_token is not None and had_stream:
                self._inner.on_stream_chunk = prev_stream


def adapt_optimizer(opt: Any) -> ContentOptimizer:
    """Return `opt` as a `ContentOptimizer`, wrapping legacy `.run()` or `.optimize()` stubs cleanly."""
    if hasattr(opt, "execute") and callable(opt.execute):
        return opt
    if hasattr(opt, "run") and callable(opt.run):
        return _RunOptimizerAdapter(opt)
    if hasattr(opt, "optimize") and callable(opt.optimize):
        return _IterativeOptimizerAdapter(opt)
    raise TypeError(
        f"Unsupported optimizer '{type(opt).__name__}': expected execute(), run(), or optimize()."
    )
