"""Unit tests for `post_optimizer.core.optimizer_contract` (Phase R1.2)."""

from typing import Iterator, List

import pytest

from post_optimizer.core.optimizer_contract import (
    adapt_optimizer,
    execute_iterative_steps,
    outcome_from_pairwise_result,
)
from post_optimizer.models import (
    CategoryEvaluation,
    EvaluationResult,
    OptimizationOutcome,
    OptimizationStepResult,
    PairwiseMatchup,
    PairwiseRunResult,
    TokenUsage,
)


def _eval(score: int) -> EvaluationResult:
    return EvaluationResult(
        evaluations=[
            CategoryEvaluation(
                category="Clarity",
                score=score,
                weight=1.0,
                reasoning=f"score={score}",
            )
        ]
    )


def _step(
    iteration: int,
    *,
    best_content: str,
    candidate_content: str,
    score: int,
    is_improvement: bool,
    patience_counter: int = 0,
    error: str = "",
    gen_inputs: dict | None = None,
    eval_inputs: dict | None = None,
    tokens: int = 10,
) -> OptimizationStepResult:
    return OptimizationStepResult(
        iteration=iteration,
        best_content=best_content,
        candidate_content=candidate_content,
        evaluation=_eval(score),
        is_improvement=is_improvement,
        patience_counter=patience_counter,
        step_usage=TokenUsage(
            prompt_tokens=tokens,
            completion_tokens=tokens,
            total_tokens=tokens * 2,
        ),
        error=error,
        generator_inputs=gen_inputs or {},
        evaluator_inputs=eval_inputs or {},
    )


def test_execute_iterative_steps_preserves_winning_evaluation_on_trailing_rejection() -> None:
    steps = [
        _step(
            0,
            best_content="baseline",
            candidate_content="baseline",
            score=6,
            is_improvement=True,
            gen_inputs={"step": 0},
            eval_inputs={"eval": 0},
        ),
        _step(
            1,
            best_content="winner post",
            candidate_content="winner post",
            score=9,
            is_improvement=True,
            gen_inputs={"step": 1},
            eval_inputs={"eval": 1},
        ),
        _step(
            2,
            best_content="winner post",
            candidate_content="worse candidate",
            score=4,
            is_improvement=False,
            patience_counter=1,
            gen_inputs={"step": 2},
            eval_inputs={"eval": 2},
        ),
    ]

    outcome = execute_iterative_steps(iter(steps), patience=2)
    assert outcome.best_content == "winner post"
    assert outcome.evaluation is not None
    assert outcome.evaluation.weighted_score() == 9.0
    assert [ev.weighted_score() for ev in outcome.scores_history] == [6.0, 9.0, 4.0]
    assert outcome.usage.total_tokens == 60
    assert outcome.early_stopped is False


def test_execute_iterative_steps_preserves_inputs_across_trailing_error_step() -> None:
    steps = [
        _step(
            0,
            best_content="good draft",
            candidate_content="good draft",
            score=8,
            is_improvement=True,
            gen_inputs={"prompt": "keep-me"},
            eval_inputs={"rubric": "keep-me"},
        ),
        _step(
            1,
            best_content="good draft",
            candidate_content="",
            score=1,
            is_improvement=False,
            patience_counter=1,
            error="Validator failed",
            gen_inputs={},
            eval_inputs={},
        ),
    ]

    outcome = execute_iterative_steps(iter(steps), patience=2)
    assert outcome.best_content == "good draft"
    assert outcome.evaluation is not None
    assert outcome.evaluation.weighted_score() == 8.0
    assert outcome.error_count == 1
    assert outcome.last_error == "Validator failed"
    assert outcome.generator_inputs == {"prompt": "keep-me"}
    assert outcome.evaluator_inputs == {"rubric": "keep-me"}


def test_execute_iterative_steps_patience_zero_and_should_stop_semantics() -> None:
    # patience=0 must NOT flag step 0 (patience_counter=0) as early_stopped
    outcome_p0 = execute_iterative_steps(
        iter(
            [
                _step(
                    0,
                    best_content="draft",
                    candidate_content="draft",
                    score=7,
                    is_improvement=True,
                    patience_counter=0,
                )
            ]
        ),
        patience=0,
    )
    assert outcome_p0.early_stopped is False

    # should_stop() breaks early and marks early_stopped=True
    seen_iterations: List[int] = []

    def _gen() -> Iterator[OptimizationStepResult]:
        yield _step(
            0, best_content="d0", candidate_content="d0", score=6, is_improvement=True
        )
        yield _step(
            1, best_content="d1", candidate_content="d1", score=8, is_improvement=True
        )
        yield _step(
            2, best_content="d2", candidate_content="d2", score=9, is_improvement=True
        )

    outcome_stopped = execute_iterative_steps(
        _gen(),
        patience=5,
        on_step=lambda s: seen_iterations.append(s.iteration),
        should_stop=lambda: len(seen_iterations) >= 2,
    )
    assert seen_iterations == [0, 1]
    assert outcome_stopped.best_content == "d1"
    assert outcome_stopped.early_stopped is True


def test_outcome_from_pairwise_result_and_adapt_optimizer_variants() -> None:
    pw = PairwiseRunResult(
        best_content="champ",
        winner_index=1,
        candidates=[{"angle": "A", "draft": "a"}, {"angle": "B", "draft": "champ"}],
        matchups=[
            PairwiseMatchup(
                candidate_a_label="A",
                candidate_b_label="B",
                winner="B",
                reasoning="sharper",
            )
        ],
        evaluation=_eval(8),
        usage=TokenUsage(prompt_tokens=20, completion_tokens=15),
        generator_inputs={"k": "v"},
        evaluator_inputs={"e": "v"},
    )
    mapped = outcome_from_pairwise_result(pw)
    assert mapped.best_content == "champ"
    assert mapped.winner_index == 1
    assert mapped.evaluation is not None and mapped.evaluation.weighted_score() == 8.0
    assert mapped.iterations_run == 1

    # 1. Native `.execute()` passthrough
    class _ExecOpt:
        def execute(self, input_text: str, **kwargs: object) -> OptimizationOutcome:
            return OptimizationOutcome(best_content=f"exec:{input_text}")

    native = _ExecOpt()
    assert adapt_optimizer(native) is native

    # 2. Legacy `.run()` adapter restores `on_status`
    statuses: List[str] = []

    class _RunStub:
        def __init__(self) -> None:
            self.on_status = None

        def run(self, input_text: str) -> PairwiseRunResult:
            if self.on_status is not None:
                self.on_status(f"running:{input_text}")
            return pw

    run_stub = _RunStub()
    run_out = adapt_optimizer(run_stub).execute("idea", on_status=statuses.append)
    assert run_out.best_content == "champ"
    assert statuses == ["running:idea"]
    assert run_stub.on_status is None

    # 3. Legacy `.optimize()` adapter restores `on_status` and `on_stream_chunk`
    tokens: List[str] = []

    class _IterStub:
        def __init__(self) -> None:
            self.patience = 2
            self.on_status = None
            self.on_stream_chunk = None

        def optimize(self, input_text: str) -> Iterator[OptimizationStepResult]:
            if self.on_stream_chunk is not None:
                self.on_stream_chunk("tok")
            yield _step(
                0,
                best_content=f"iter:{input_text}",
                candidate_content=f"iter:{input_text}",
                score=7,
                is_improvement=True,
            )

    iter_stub = _IterStub()
    iter_out = adapt_optimizer(iter_stub).execute("hello", on_token=tokens.append)
    assert iter_out.best_content == "iter:hello"
    assert tokens == ["tok"]
    assert iter_stub.on_stream_chunk is None

    # 4. Invalid object raises TypeError
    with pytest.raises(TypeError, match="Unsupported optimizer"):
        adapt_optimizer(object())
