"""
Platform-Aware Hill-Climbing Optimizers (Single Post & Multi-Part Thread/Carousel) for v8:
- Supports X, LinkedIn, Instagram (Post & Carousel), and Facebook via PlatformProfile
- Accurate token tracking via LM GLOBAL_HISTORY delta
- Live stage status callbacks (`on_status`) + token-by-token streaming (`on_stream_chunk`)
- Optional Parallel Multi-Angle Opening (dspy.Parallel + dspy.MultiChainComparison)
"""

from collections import defaultdict
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import dspy

from post_optimizer.constants import (
    DEFAULT_THREAD_LENGTH,
    GENERATOR_BASE_TEMPERATURE,
    GENERATOR_MAX_TEMPERATURE,
    GENERATOR_TEMP_STEP,
    MAX_FAILED_ATTEMPTS_CONTEXT,
)
from post_optimizer.core.dspy_modules import (
    ParallelAngleExplorerModule,
    PostValidator,
    SurgicalTweetRefinerModule,
    ThreadDrafterModule,
    ThreadEvaluatorModule,
    ThreadOutlineModule,
    TweetEvaluatorModule,
    TweetGeneratorModule,
)
from post_optimizer.core.optimizer_contract import execute_iterative_steps
from post_optimizer.helpers import (
    collect_lm_history_usage,
    extract_weakest_critique,
    format_evaluation_for_generator,
    format_failed_attempts,
    format_thread_for_prompt,
    is_valid_tweet,
    normalize_categories,
    snapshot_lm_history,
    thread_tweet_max_length,
)
from post_optimizer.models import (
    CategoryConfig,
    EvaluationResult,
    FailedAttempt,
    ModelPricing,
    OptimizationOutcome,
    OptimizationStepResult,
    PlatformProfile,
    RegisterPack,
    ThreadBeat,
    TokenUsage,
)
from post_optimizer.platforms import get_platform_profile

_FATAL_ERROR_MARKERS = (
    "401",
    "402",
    "unauthorized",
    "invalid api key",
    "invalid_api_key",
    "insufficient credits",
    "insufficient_quota",
    "openrouter_api_key",
    "authenticationerror",
)


def _is_fatal_api_error(exc: Exception) -> bool:
    """Detect auth/billing errors that cannot recover via retries."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in msg for marker in _FATAL_ERROR_MARKERS)


class _BaseIterativeOptimizer:
    """Shared LM-context, status emission, temperature scheduling, and evaluation usage helpers."""

    evaluator: Any
    generator_lm: dspy.LM
    evaluator_lm: dspy.LM
    adapter: Optional[Any]
    run_seed: int
    patience: int
    pricing_map: Optional[Dict[str, ModelPricing]]
    on_status: Optional[Callable[[str], None]]
    on_stream_chunk: Optional[Callable[[str], None]]

    def optimize(self, initial_text: str) -> Iterator[OptimizationStepResult]:
        raise NotImplementedError

    def execute(
        self,
        input_text: str,
        *,
        on_step: Optional[Callable[[OptimizationStepResult], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> OptimizationOutcome:
        """Unified `ContentOptimizer.execute()` consuming `self.optimize()`."""
        prev_status = self.on_status
        prev_stream = self.on_stream_chunk
        if on_status is not None:
            self.on_status = on_status
        if on_token is not None:
            self.on_stream_chunk = on_token
        try:
            return execute_iterative_steps(
                self.optimize(input_text),
                patience=self.patience,
                on_step=on_step,
                should_stop=should_stop,
            )
        finally:
            if on_status is not None:
                self.on_status = prev_status
            if on_token is not None:
                self.on_stream_chunk = prev_stream

    def _emit_status(self, message: str) -> None:
        if self.on_status is not None:
            self.on_status(message)

    def _ctx(self, lm: dspy.LM) -> Any:
        if self.adapter is not None:
            return dspy.context(lm=lm, adapter=self.adapter, track_usage=True)
        return dspy.context(lm=lm, track_usage=True)

    def _get_step_generator_lm(
        self, iteration: int, patience_counter: int
    ) -> Tuple[dspy.LM, float]:
        temp = min(
            GENERATOR_MAX_TEMPERATURE,
            round(
                GENERATOR_BASE_TEMPERATURE + patience_counter * GENERATOR_TEMP_STEP, 2
            ),
        )
        rollout_id = self.run_seed * 10000 + iteration * 10
        return self.generator_lm.copy(temperature=temp, rollout_id=rollout_id), temp

    def _run_evaluated_call(
        self, call_fn: Callable[[], EvaluationResult]
    ) -> Tuple[EvaluationResult, TokenUsage]:
        snap = snapshot_lm_history(self.evaluator_lm)
        with self._ctx(self.evaluator_lm):
            res = call_fn()
        usage = collect_lm_history_usage(
            snap,
            self.evaluator_lm,
            fallback_usage=self.evaluator.last_usage,
            pricing_map=self.pricing_map,
        )
        return res, usage


class HillClimbingOptimizer(_BaseIterativeOptimizer):
    """Platform-aware hill-climbing optimizer for single-post formats (X, LinkedIn, IG, FB)."""

    def __init__(
        self,
        generator: TweetGeneratorModule,
        evaluator: TweetEvaluatorModule,
        categories: Sequence[Union[CategoryConfig, str]],
        generator_lm: dspy.LM,
        evaluator_lm: dspy.LM,
        platform: Optional[PlatformProfile] = None,
        platform_context: str = "",
        adapter: Optional[Any] = None,
        angle_explorer: Optional[ParallelAngleExplorerModule] = None,
        max_iterations: int = 10,
        patience: int = 5,
        style_examples: Optional[List[str]] = None,
        run_seed: int = 0,
        enable_streaming: bool = True,
        polish_draft: bool = False,
        banned_phrases: Optional[Sequence[str]] = None,
        pricing_map: Optional[Dict[str, ModelPricing]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_stream_chunk: Optional[Callable[[str], None]] = None,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ):
        self.generator = generator
        self.evaluator = evaluator
        self.categories = normalize_categories(categories)
        self.generator_lm = generator_lm
        self.evaluator_lm = evaluator_lm
        self.platform = platform or get_platform_profile("x_single")
        self.platform_context = platform_context
        self.adapter = adapter
        self.angle_explorer = angle_explorer
        self.max_iterations = max_iterations
        self.patience = patience
        self.style_examples = style_examples or []
        self.run_seed = run_seed
        self.enable_streaming = enable_streaming
        self.polish_draft = polish_draft
        self.banned_phrases = list(banned_phrases) if banned_phrases else []
        self.pricing_map = pricing_map
        self.on_status = on_status
        self.on_stream_chunk = on_stream_chunk
        self.register_pack = register_pack
        self.warmth_level = warmth_level
        self.language = language

    def _evaluate(
        self,
        tweet_text: str,
        original_text: str,
        current_best_tweet: str,
    ) -> Tuple[EvaluationResult, TokenUsage]:
        return self._run_evaluated_call(
            lambda: self.evaluator(
                tweet_text=tweet_text,
                categories=self.categories,
                original_text=original_text,
                current_best_tweet=current_best_tweet,
                platform_context=self.platform_context,
            )
        )

    def optimize(self, initial_text: str) -> Iterator[OptimizationStepResult]:
        initial_text = initial_text.strip()
        failed_attempts: List[FailedAttempt] = []
        patience_counter = 0

        # Score user draft as Baseline ONLY when user explicitly opted into "Polish existing draft"
        fits_platform = is_valid_tweet(
            initial_text,
            max_length=self.platform.max_chars,
            counts_urls_as_23=self.platform.counts_urls_as_23,
        )
        treat_as_baseline = self.polish_draft and fits_platform

        if treat_as_baseline:
            self._emit_status(
                f"📌 Scoring your draft as {self.platform.short_label} Baseline..."
            )
            baseline_score, eval_usage = self._evaluate(
                tweet_text=initial_text,
                original_text=initial_text,
                current_best_tweet="",
            )
            best_post = initial_text
            best_score = baseline_score

            yield OptimizationStepResult(
                iteration=0,
                best_content=best_post,
                candidate_content=best_post,
                evaluation=best_score,
                is_improvement=True,
                is_baseline=True,
                patience_counter=0,
                temperature_used=0.0,
                step_usage=eval_usage,
                generator_inputs={},
                evaluator_inputs={
                    "original_text": initial_text,
                    "current_best_tweet": "",
                    "tweet_text": initial_text,
                },
            )
            start_iteration = 1
        else:
            step_lm, temp_used = self._get_step_generator_lm(
                iteration=0, patience_counter=0
            )
            parallel_cands: List[Dict[str, str]] = []
            snap = snapshot_lm_history(step_lm)

            with self._ctx(step_lm):
                if self.angle_explorer is not None:
                    self._emit_status(
                        f"⚡ Exploring 3 angles for {self.platform.short_label} in parallel..."
                    )
                    first_post, parallel_cands = self.angle_explorer(
                        input_text=initial_text,
                        categories=self.categories,
                        style_examples=self.style_examples,
                        platform_context=self.platform_context,
                        max_chars=self.platform.max_chars,
                        counts_urls_as_23=self.platform.counts_urls_as_23,
                        platform=self.platform,
                        strip_numbering=False,
                        banned_phrases=self.banned_phrases,
                        register_pack=self.register_pack,
                        warmth_level=self.warmth_level,
                        language=self.language,
                    )
                    fb_usage = self.angle_explorer.last_usage
                else:
                    self._emit_status(
                        f"✍️ Drafting initial {self.platform.item_label}..."
                    )
                    first_post = self.generator(
                        input_text=initial_text,
                        categories=self.categories,
                        current_tweet="",
                        previous_evaluation=None,
                        failed_attempts=[],
                        style_examples=self.style_examples,
                        platform_context=self.platform_context,
                        banned_phrases=self.banned_phrases,
                        on_stream_chunk=self.on_stream_chunk,
                        enable_streaming=self.enable_streaming,
                        register_pack=self.register_pack,
                        warmth_level=self.warmth_level,
                        language=self.language,
                    )
                    fb_usage = self.generator.last_usage

            gen_usage = collect_lm_history_usage(
                snap, step_lm, fallback_usage=fb_usage, pricing_map=self.pricing_map
            )
            first_val = PostValidator.validate_single(
                first_post,
                platform=self.platform,
                banned_phrases=self.banned_phrases,
                register_pack=self.register_pack,
                warmth_level=self.warmth_level,
                language=self.language,
            )
            if not first_val.is_valid:
                raise RuntimeError(
                    f"Initial draft failed platform constraints: {first_val.feedback_line()}"
                )
            self._emit_status("🧪 Evaluating initial draft...")
            first_score, eval_usage = self._evaluate(
                tweet_text=first_post,
                original_text=initial_text,
                current_best_tweet="",
            )
            best_post = first_post
            best_score = first_score

            yield OptimizationStepResult(
                iteration=1,
                best_content=best_post,
                candidate_content=best_post,
                evaluation=best_score,
                is_improvement=True,
                is_baseline=False,
                patience_counter=0,
                temperature_used=temp_used,
                step_usage=gen_usage + eval_usage,
                parallel_candidates=parallel_cands,
                generator_inputs={
                    "platform": self.platform.id,
                    "input_text": initial_text,
                    "mode": "parallel_multi_angle" if parallel_cands else "standard",
                },
                evaluator_inputs={
                    "original_text": initial_text,
                    "current_best_tweet": "",
                    "tweet_text": first_post,
                },
            )
            start_iteration = 2

        for iteration in range(start_iteration, self.max_iterations + 1):
            recent_failures = failed_attempts[-MAX_FAILED_ATTEMPTS_CONTEXT:]
            step_lm, temp_used = self._get_step_generator_lm(
                iteration, patience_counter
            )
            parallel_cands = []
            gen_usage = TokenUsage()

            use_parallel_now = self.angle_explorer is not None and iteration == 1

            generator_inputs = {
                "platform": self.platform.id,
                "input_text": initial_text,
                "current_tweet": best_post,
                "previous_evaluation": format_evaluation_for_generator(best_score),
                "failed_attempts": format_failed_attempts(recent_failures),
                "strategy": "parallel_3_angles + MultiChainComparison"
                if use_parallel_now
                else "hill_climbing_refine",
            }

            try:
                snap = snapshot_lm_history(step_lm)
                with self._ctx(step_lm):
                    if use_parallel_now and self.angle_explorer is not None:
                        self._emit_status(
                            f"⚡ Iteration {iteration}/{self.max_iterations} — Exploring 3 angles in parallel..."
                        )
                        candidate_post, parallel_cands = self.angle_explorer(
                            input_text=initial_text,
                            categories=self.categories,
                            style_examples=self.style_examples,
                            platform_context=self.platform_context,
                            max_chars=self.platform.max_chars,
                            counts_urls_as_23=self.platform.counts_urls_as_23,
                            platform=self.platform,
                            strip_numbering=False,
                            banned_phrases=self.banned_phrases,
                            register_pack=self.register_pack,
                            warmth_level=self.warmth_level,
                            language=self.language,
                        )
                        fb_usage = self.angle_explorer.last_usage
                    else:
                        self._emit_status(
                            f"✍️ Iteration {iteration}/{self.max_iterations} — Generating {self.platform.item_label} (temp={temp_used:.1f})..."
                        )
                        candidate_post = self.generator(
                            input_text=initial_text,
                            categories=self.categories,
                            current_tweet=best_post,
                            previous_evaluation=best_score,
                            failed_attempts=recent_failures,
                            style_examples=self.style_examples,
                            platform_context=self.platform_context,
                            banned_phrases=self.banned_phrases,
                            on_stream_chunk=self.on_stream_chunk,
                            enable_streaming=self.enable_streaming,
                            register_pack=self.register_pack,
                            warmth_level=self.warmth_level,
                            language=self.language,
                        )
                        fb_usage = self.generator.last_usage

                gen_usage = collect_lm_history_usage(
                    snap, step_lm, fallback_usage=fb_usage, pricing_map=self.pricing_map
                )

                # Hard PostValidator gate before scoring or promoting candidate
                cand_val = PostValidator.validate_single(
                    candidate_post,
                    platform=self.platform,
                    banned_phrases=self.banned_phrases,
                    register_pack=self.register_pack,
                    warmth_level=self.warmth_level,
                    language=self.language,
                )
                if not cand_val.is_valid:
                    raise ValueError(
                        f"Candidate rejected by PostValidator: {cand_val.feedback_line()}"
                    )

                evaluator_inputs = {
                    "original_text": initial_text,
                    "current_best_tweet": best_post,
                    "tweet_text": candidate_post,
                }
                self._emit_status(
                    f"🧪 Iteration {iteration}/{self.max_iterations} — Evaluating candidate..."
                )
                candidate_score, eval_usage = self._evaluate(
                    tweet_text=candidate_post,
                    original_text=initial_text,
                    current_best_tweet=best_post,
                )

                is_improvement = (
                    candidate_score.weighted_score() > best_score.weighted_score()
                )

                if is_improvement:
                    best_post = candidate_post
                    best_score = candidate_score
                    patience_counter = 0
                else:
                    patience_counter += 1
                    failed_attempts.append(
                        FailedAttempt(
                            iteration=iteration,
                            content_preview=candidate_post[:280],
                            score=candidate_score.weighted_score(),
                            key_critique=extract_weakest_critique(candidate_score),
                        )
                    )

                yield OptimizationStepResult(
                    iteration=iteration,
                    best_content=best_post,
                    candidate_content=candidate_post,
                    evaluation=candidate_score,
                    is_improvement=is_improvement,
                    patience_counter=patience_counter,
                    temperature_used=temp_used,
                    step_usage=gen_usage + eval_usage,
                    parallel_candidates=parallel_cands,
                    generator_inputs=generator_inputs,
                    evaluator_inputs=evaluator_inputs,
                )

            except Exception as e:
                patience_counter += 1
                failed_attempts.append(
                    FailedAttempt(
                        iteration=iteration,
                        content_preview="(generation/evaluation error)",
                        score=0.0,
                        key_critique=str(e),
                    )
                )
                yield OptimizationStepResult(
                    iteration=iteration,
                    best_content=best_post,
                    candidate_content="",
                    evaluation=best_score,
                    is_improvement=False,
                    patience_counter=patience_counter,
                    temperature_used=temp_used,
                    step_usage=gen_usage,
                    parallel_candidates=parallel_cands,
                    generator_inputs=generator_inputs,
                    evaluator_inputs={},
                    error=str(e),
                )
                if _is_fatal_api_error(e):
                    break

            if patience_counter >= self.patience:
                break


class SurgicalThreadOptimizer(_BaseIterativeOptimizer):
    """Surgical Hill-Climbing optimizer for multi-part formats (X Thread & Instagram Carousel)."""

    MAX_CONSECUTIVE_FAILS_PER_TWEET = 2

    def __init__(
        self,
        outliner: ThreadOutlineModule,
        drafter: ThreadDrafterModule,
        refiner: SurgicalTweetRefinerModule,
        evaluator: ThreadEvaluatorModule,
        categories: Sequence[Union[CategoryConfig, str]],
        generator_lm: dspy.LM,
        evaluator_lm: dspy.LM,
        platform: Optional[PlatformProfile] = None,
        platform_context: str = "",
        adapter: Optional[Any] = None,
        angle_explorer: Optional[ParallelAngleExplorerModule] = None,
        target_length: int = DEFAULT_THREAD_LENGTH,
        max_iterations: int = 10,
        patience: int = 5,
        style_examples: Optional[List[str]] = None,
        run_seed: int = 0,
        reserve_numbering: bool = True,
        enable_streaming: bool = True,
        banned_phrases: Optional[Sequence[str]] = None,
        pricing_map: Optional[Dict[str, ModelPricing]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_stream_chunk: Optional[Callable[[str], None]] = None,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ):
        self.outliner = outliner
        self.drafter = drafter
        self.refiner = refiner
        self.evaluator = evaluator
        self.categories = normalize_categories(categories)
        self.generator_lm = generator_lm
        self.evaluator_lm = evaluator_lm
        self.platform = platform or get_platform_profile("x_thread")
        self.platform_context = platform_context
        self.adapter = adapter
        self.angle_explorer = angle_explorer
        self.target_length = target_length
        self.max_iterations = max_iterations
        self.patience = patience
        self.style_examples = style_examples or []
        self.run_seed = run_seed
        self.max_chars = thread_tweet_max_length(
            reserve_numbering=reserve_numbering and self.platform.id == "x_thread",
            base_max_chars=self.platform.max_chars,
        )
        self.enable_streaming = enable_streaming
        self.banned_phrases = list(banned_phrases) if banned_phrases else []
        self.pricing_map = pricing_map
        self.on_status = on_status
        self.on_stream_chunk = on_stream_chunk
        self.register_pack = register_pack
        self.warmth_level = warmth_level
        self.language = language

    def _evaluate(
        self,
        candidate_thread: List[str],
        original_text: str,
        current_best_thread: Optional[List[str]] = None,
    ) -> Tuple[EvaluationResult, TokenUsage]:
        return self._run_evaluated_call(
            lambda: self.evaluator(
                candidate_thread=candidate_thread,
                categories=self.categories,
                original_text=original_text,
                current_best_thread=current_best_thread,
                item_label=self.platform.item_label,
                platform_context=self.platform_context,
            )
        )

    def _select_target_index(
        self,
        suggested_idx: int,
        tweet_count: int,
        consecutive_fails: Dict[int, int],
    ) -> int:
        if consecutive_fails[suggested_idx] < self.MAX_CONSECUTIVE_FAILS_PER_TWEET:
            return suggested_idx
        for offset in range(1, tweet_count):
            alt = (suggested_idx + offset) % tweet_count
            if consecutive_fails[alt] < self.MAX_CONSECUTIVE_FAILS_PER_TWEET:
                return alt
        consecutive_fails.clear()
        return suggested_idx

    def optimize(self, initial_text: str) -> Iterator[OptimizationStepResult]:
        initial_text = initial_text.strip()
        patience_counter = 0
        failed_by_index: Dict[int, List[FailedAttempt]] = defaultdict(list)
        consecutive_fails: Dict[int, int] = defaultdict(int)
        label = self.platform.item_label

        step_lm, temp_used = self._get_step_generator_lm(
            iteration=0, patience_counter=0
        )
        parallel_cands: List[Dict[str, str]] = []
        snap0 = snapshot_lm_history(step_lm)

        with self._ctx(step_lm):
            self._emit_status(
                f"📋 Planning {self.target_length}-{label.lower()} Beat Sheet..."
            )
            beats: List[ThreadBeat] = self.outliner(
                input_text=initial_text,
                target_length=self.target_length,
                categories=self.categories,
                style_examples=self.style_examples,
                platform_context=self.platform_context,
            )

            self._emit_status(f"✍️ Drafting initial {len(beats)} {label.lower()}s...")
            best_thread: List[str] = self.drafter(
                input_text=initial_text,
                beats=beats,
                max_chars=self.max_chars,
                style_examples=self.style_examples,
                platform_context=self.platform_context,
                banned_phrases=self.banned_phrases,
                register_pack=self.register_pack,
                warmth_level=self.warmth_level,
                language=self.language,
            )

            if self.angle_explorer is not None and best_thread:
                try:
                    self._emit_status(
                        f"⚡ Strengthening {label} #1 (Hook/Cover) with 3 parallel angles..."
                    )
                    hook_context = (
                        f"Original topic:\n{initial_text}\n\n"
                        f"Opening goal: {beats[0].key_point}\n"
                        f"Must lead smoothly into {label} 2: {best_thread[1] if len(best_thread) > 1 else ''}"
                    )
                    strong_hook, parallel_cands = self.angle_explorer(
                        input_text=hook_context,
                        categories=self.categories,
                        style_examples=self.style_examples,
                        platform_context=self.platform_context,
                        max_chars=self.max_chars,
                        counts_urls_as_23=self.platform.counts_urls_as_23,
                        platform=self.platform,
                        strip_numbering=True,
                        banned_phrases=self.banned_phrases,
                        register_pack=self.register_pack,
                        warmth_level=self.warmth_level,
                        language=self.language,
                    )
                    if strong_hook:
                        hook_val = PostValidator.validate_single(
                            strong_hook,
                            platform=self.platform,
                            custom_max_chars=self.max_chars,
                            strip_numbering=True,
                            banned_phrases=self.banned_phrases,
                            register_pack=self.register_pack,
                            warmth_level=self.warmth_level,
                            language=self.language,
                        )
                        if hook_val.is_valid:
                            best_thread[0] = strong_hook
                except Exception as e:
                    self._emit_status(
                        f"⚠️ Parallel hook exploration skipped ({e}); keeping drafted {label} #1."
                    )

        step0_gen_usage = collect_lm_history_usage(
            snap0, step_lm, pricing_map=self.pricing_map
        )

        # Align beats length with best_thread while preserving hook/payoff roles
        if len(beats) > len(best_thread):
            beats = beats[: len(best_thread)]
        while len(beats) < len(best_thread):
            idx = len(beats)
            beats.append(
                ThreadBeat(
                    index=idx,
                    role="payoff" if idx == len(best_thread) - 1 else "body",
                    key_point="Support and conclude smoothly.",
                    transition_goal="Maintain flow with adjacent parts.",
                )
            )
        if beats:
            beats[0].role = "hook"
            if len(beats) > 1:
                beats[-1].role = "payoff"

        self._emit_status(
            f"🧪 Evaluating initial {self.platform.short_label} & pinpointing weakest {label.lower()}..."
        )
        best_score, eval_usage = self._evaluate(
            candidate_thread=best_thread,
            original_text=initial_text,
            current_best_thread=None,
        )

        yield OptimizationStepResult(
            iteration=0,
            best_content=list(best_thread),
            candidate_content=list(best_thread),
            evaluation=best_score,
            is_improvement=True,
            is_baseline=True,
            patience_counter=0,
            temperature_used=temp_used,
            target_tweet_index=None,
            step_usage=step0_gen_usage + eval_usage,
            parallel_candidates=parallel_cands,
            generator_inputs={
                "platform": self.platform.id,
                "input_text": initial_text,
                "beats": [b.model_dump() for b in beats[: len(best_thread)]],
            },
            evaluator_inputs={
                "original_text": initial_text,
                "current_best_thread": "",
                "candidate_thread": format_thread_for_prompt(
                    best_thread, item_label=label
                ),
            },
        )

        for iteration in range(1, self.max_iterations + 1):
            suggested_idx = best_score.weakest_tweet_index or 0
            target_idx = self._select_target_index(
                suggested_idx, len(best_thread), consecutive_fails
            )

            prev_part = (
                best_thread[target_idx - 1]
                if target_idx > 0
                else "(START - THIS IS THE HOOK / COVER)"
            )
            target_part = best_thread[target_idx]
            next_part = (
                best_thread[target_idx + 1]
                if target_idx < len(best_thread) - 1
                else "(END - THIS IS THE PAYOFF / CTA)"
            )

            critique = (
                best_score.weakest_tweet_critique
                if target_idx == suggested_idx and best_score.weakest_tweet_critique
                else f"{extract_weakest_critique(best_score)}. Tighten punchiness and flow with neighboring parts."
            )
            recent_failures = failed_by_index[target_idx][-MAX_FAILED_ATTEMPTS_CONTEXT:]
            step_lm, temp_used = self._get_step_generator_lm(
                iteration, patience_counter
            )

            generator_inputs = {
                "platform": self.platform.id,
                "target_tweet_index": target_idx,
                "beat": beats[target_idx].model_dump(),
                "prev_tweet": prev_part,
                "target_tweet": target_part,
                "next_tweet": next_part,
                "critique": critique,
                "failed_attempts": format_failed_attempts(recent_failures),
            }

            ref_usage = TokenUsage()
            try:
                snap = snapshot_lm_history(step_lm)
                self._emit_status(
                    f"🔧 Iteration {iteration}/{self.max_iterations} — Surgically refining {label} #{target_idx + 1}..."
                )
                with self._ctx(step_lm):
                    refined_part = self.refiner(
                        original_text=initial_text,
                        beat=beats[target_idx],
                        prev_tweet=prev_part,
                        target_tweet=target_part,
                        next_tweet=next_part,
                        critique=critique,
                        failed_attempts=recent_failures,
                        style_examples=self.style_examples,
                        platform_context=self.platform_context,
                        max_chars=self.max_chars,
                        banned_phrases=self.banned_phrases,
                        on_stream_chunk=self.on_stream_chunk,
                        enable_streaming=self.enable_streaming,
                        register_pack=self.register_pack,
                        warmth_level=self.warmth_level,
                        language=self.language,
                    )
                ref_usage = collect_lm_history_usage(
                    snap,
                    step_lm,
                    fallback_usage=self.refiner.last_usage,
                    pricing_map=self.pricing_map,
                )

                # Hard PostValidator gate before scoring or accepting refined slot
                slot_val = PostValidator.validate_single(
                    refined_part,
                    platform=self.platform,
                    custom_max_chars=self.max_chars,
                    strip_numbering=True,
                    banned_phrases=self.banned_phrases,
                    register_pack=self.register_pack,
                    enable_ngram_override=False,
                    warmth_level=self.warmth_level,
                    language=self.language,
                )
                if not slot_val.is_valid:
                    raise ValueError(
                        f"Refined {label} #{target_idx + 1} rejected by PostValidator: {slot_val.feedback_line()}"
                    )

                candidate_thread = list(best_thread)
                candidate_thread[target_idx] = refined_part

                evaluator_inputs = {
                    "original_text": initial_text,
                    "current_best_thread": format_thread_for_prompt(
                        best_thread, item_label=label
                    ),
                    "candidate_thread": format_thread_for_prompt(
                        candidate_thread, item_label=label
                    ),
                }

                self._emit_status(
                    f"🧪 Iteration {iteration}/{self.max_iterations} — Evaluating updated {self.platform.short_label}..."
                )
                candidate_score, eval_usage = self._evaluate(
                    candidate_thread=candidate_thread,
                    original_text=initial_text,
                    current_best_thread=best_thread,
                )

                is_improvement = (
                    candidate_score.weighted_score() > best_score.weighted_score()
                )

                if is_improvement:
                    best_thread = candidate_thread
                    best_score = candidate_score
                    patience_counter = 0
                    consecutive_fails[target_idx] = 0
                else:
                    patience_counter += 1
                    consecutive_fails[target_idx] += 1
                    failed_by_index[target_idx].append(
                        FailedAttempt(
                            iteration=iteration,
                            content_preview=refined_part,
                            score=candidate_score.weighted_score(),
                            key_critique=extract_weakest_critique(candidate_score),
                        )
                    )

                yield OptimizationStepResult(
                    iteration=iteration,
                    best_content=list(best_thread),
                    candidate_content=list(candidate_thread),
                    evaluation=candidate_score,
                    is_improvement=is_improvement,
                    patience_counter=patience_counter,
                    temperature_used=temp_used,
                    target_tweet_index=target_idx,
                    step_usage=ref_usage + eval_usage,
                    generator_inputs=generator_inputs,
                    evaluator_inputs=evaluator_inputs,
                )

            except Exception as e:
                patience_counter += 1
                consecutive_fails[target_idx] += 1
                failed_by_index[target_idx].append(
                    FailedAttempt(
                        iteration=iteration,
                        content_preview="(refinement/evaluation error)",
                        score=0.0,
                        key_critique=str(e),
                    )
                )
                yield OptimizationStepResult(
                    iteration=iteration,
                    best_content=list(best_thread),
                    candidate_content=list(best_thread),
                    evaluation=best_score,
                    is_improvement=False,
                    patience_counter=patience_counter,
                    temperature_used=temp_used,
                    target_tweet_index=target_idx,
                    step_usage=ref_usage,
                    generator_inputs=generator_inputs,
                    evaluator_inputs={},
                    error=str(e),
                )
                if _is_fatal_api_error(e):
                    break

            if patience_counter >= self.patience:
                break
