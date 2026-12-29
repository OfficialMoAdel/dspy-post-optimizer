"""
Parallel Multi-Angle Exploration & Pairwise Tournament Optimizer (v9):
- Generates 3 distinct angles concurrently via dspy.Parallel
- Enforces deterministic PostValidator hard gate (with 1 targeted repair if needed)
- Runs head-to-head Pairwise Tournament Judging (full multi-line candidates + platform context)
- Returns winning draft + all valid alternatives for 1-click switching in Creator Studio
"""

import inspect
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import dspy

from post_optimizer.constants import (
    GENERATOR_BASE_TEMPERATURE,
    HOOK_ANGLES,
    TWEET_MAX_LENGTH,
)
from post_optimizer.core.evaluator import TweetEvaluatorModule
from post_optimizer.core.optimizer_contract import (
    PAIRWISE_STRATEGY,
    outcome_from_pairwise_result,
)
from post_optimizer.core.validators import PostValidator, repair_lm_context
from post_optimizer.helpers import (
    clean_tweet_text,
    collect_lm_history_usage,
    extract_prediction_usage,
    find_banned_phrases,
    format_categories_for_prompt,
    format_style_examples,
    has_ai_preamble,
    normalize_categories,
    snapshot_lm_history,
    strip_leading_numbering,
)
from post_optimizer.models import (
    CategoryConfig,
    ModelPricing,
    OptimizationOutcome,
    OptimizationStepResult,
    PairwiseMatchup,
    PairwiseRunResult,
    PlatformProfile,
    RegisterPack,
    TokenUsage,
)
from post_optimizer.platforms import get_platform_profile


class AngleTweetDraft(dspy.Signature):
    """Draft a sharp social post or opening hook from input_text using the specified creative angle.
    Follow all platform rules and language instructions in style_examples, stay faithful to the
    facts in input_text, avoid AI clichés, and stay strictly <= max_chars. Output ONLY the post text."""

    input_text: str = dspy.InputField(desc="Original concept, notes, or hook beat")
    angle: str = dspy.InputField(desc="Specific creative angle to explore")
    categories: List[str] = dspy.InputField(
        desc="Numbered evaluation criteria and weights"
    )
    style_examples: str = dspy.InputField(
        desc="Platform rules, persona, language, and optional author style examples"
    )
    max_chars: int = dspy.InputField(desc="Hard maximum effective character count")
    improved_tweet: str = dspy.OutputField(
        desc="ONLY the drafted post/hook text, strictly <= max_chars, no quotes or preamble"
    )


class AngleSynthesis(dspy.Signature):
    """Compare the FULL multi-line candidate_drafts produced from different angles and synthesize
    the single strongest, punchiest, most human post/hook. Preserve ALL paragraphs and structure
    appropriate for the platform, follow every platform rule, persona, and language directive in
    style_examples, preserve all real facts from input_text, avoid AI clichés, and strictly obey
    max_chars. Output ONLY the winning text."""

    input_text: str = dspy.InputField(desc="Original concept or hook beat")
    candidate_drafts: str = dspy.InputField(
        desc="Full multi-line candidate drafts from each explored angle"
    )
    categories: List[str] = dspy.InputField(
        desc="Numbered evaluation criteria and weights"
    )
    style_examples: str = dspy.InputField(
        desc="Platform rules, persona, language, and optional author style examples"
    )
    max_chars: int = dspy.InputField(desc="Hard maximum effective character count")
    improved_tweet: str = dspy.OutputField(
        desc="ONLY the single best synthesized post/hook text, strictly <= max_chars, no quotes or preamble"
    )


class PairwiseCompare(dspy.Signature):
    """Compare Candidate A and Candidate B head-to-head for the target platform described in
    platform_context. Pick whichever post stops the scroll better, sounds more authentically
    human (zero AI clichés), stays faithful to original_text, obeys the required output language
    and dialect, and satisfies the weighted categories. Return ONLY 'A' or 'B' in winner."""

    original_text: str = dspy.InputField(desc="Original concept or source notes")
    platform_context: str = dspy.InputField(
        desc="Target platform rules, fold limits, persona, and required output language/dialect"
    )
    categories: List[str] = dspy.InputField(
        desc="Numbered evaluation criteria and their weights"
    )
    candidate_a: str = dspy.InputField(desc="Full multi-line Candidate A post")
    candidate_b: str = dspy.InputField(desc="Full multi-line Candidate B post")
    winner: Literal["A", "B"] = dspy.OutputField(
        desc="Strictly 'A' or 'B' indicating the stronger post"
    )
    reasoning: str = dspy.OutputField(
        desc="Concise 2-sentence explanation of why the winner outperforms the runner-up"
    )


class PairwiseJudgeModule(dspy.Module):
    """Head-to-head pairwise judge comparing two full multi-line candidates."""

    def __init__(self):
        super().__init__()
        self.compare = dspy.ChainOfThought(PairwiseCompare)
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        original_text: str,
        candidate_a: str,
        candidate_b: str,
        categories: Sequence[Union[CategoryConfig, str]],
        platform_context: str = "",
        label_a: str = "Candidate A",
        label_b: str = "Candidate B",
    ) -> PairwiseMatchup:
        self.last_usage = TokenUsage()
        cat_configs = normalize_categories(categories)
        formatted_cats = format_categories_for_prompt(cat_configs)
        res = self.compare(
            original_text=original_text,
            platform_context=platform_context
            or "Evaluate hook strength, authenticity, clarity, and platform fit.",
            categories=formatted_cats,
            candidate_a=candidate_a,
            candidate_b=candidate_b,
        )
        self.last_usage = extract_prediction_usage(res)
        raw_winner = str(getattr(res, "winner", "A") or "A").strip().upper()
        winner: Literal["A", "B"] = "B" if raw_winner.startswith("B") else "A"
        reasoning = (
            str(getattr(res, "reasoning", "") or "").strip()
            or f"Selected {label_a if winner == 'A' else label_b} for stronger hook and clarity."
        )
        return PairwiseMatchup(
            candidate_a_label=label_a,
            candidate_b_label=label_b,
            winner=winner,
            reasoning=reasoning,
        )


class ParallelAngleExplorerModule(dspy.Module):
    """Runs 3 creative angles concurrently via dspy.Parallel, then synthesizes full multi-line drafts."""

    def __init__(self, angles: Optional[List[str]] = None):
        super().__init__()
        self.angles = angles or list(HOOK_ANGLES)
        self.angle_drafter = dspy.ChainOfThought(AngleTweetDraft)
        self.synthesizer = dspy.ChainOfThought(AngleSynthesis)
        self.last_usage: TokenUsage = TokenUsage()
        self.last_candidates: List[Dict[str, str]] = []

    def draft_angles(
        self,
        input_text: str,
        categories: Sequence[Union[CategoryConfig, str]],
        style_examples: Optional[List[str]] = None,
        platform_context: str = "",
        max_chars: int = TWEET_MAX_LENGTH,
        counts_urls_as_23: bool = True,
        platform: Optional[PlatformProfile] = None,
        strip_numbering: bool = False,
        repair_invalid: bool = True,
        banned_phrases: Optional[Sequence[str]] = None,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Tuple[List[Dict[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
        """Generate 3 angles in parallel, validate through PostValidator, and optionally repair invalid ones."""
        self.last_usage = TokenUsage()
        self.last_candidates = []

        target_platform = platform or PlatformProfile(
            id="x_single" if counts_urls_as_23 else "custom",
            name="Target Platform",
            short_label="Target",
            icon="",
            kind="multi" if strip_numbering else "single",
            max_chars=max_chars,
            counts_urls_as_23=counts_urls_as_23,
        )

        cat_configs = normalize_categories(categories)
        formatted_cats = format_categories_for_prompt(cat_configs)
        style_text = format_style_examples(
            style_examples, platform_context=platform_context
        )

        exec_pairs = []
        for angle in self.angles:
            example = dspy.Example(
                input_text=input_text,
                angle=angle,
                categories=formatted_cats,
                style_examples=style_text,
                max_chars=max_chars,
            ).with_inputs(
                "input_text", "angle", "categories", "style_examples", "max_chars"
            )
            exec_pairs.append((self.angle_drafter, example))

        parallel = dspy.Parallel(
            num_threads=len(exec_pairs),
            max_errors=max(1, len(exec_pairs) - 1),
            provide_traceback=False,
            disable_progress_bar=True,
        )
        raw_results = parallel(exec_pairs)

        valid_drafts: List[Tuple[str, str]] = []
        fallback_non_empty: List[Tuple[str, str]] = []
        candidates_meta: List[Dict[str, str]] = []
        active_lm = dspy.settings.lm

        for idx, (angle, pred) in enumerate(zip(self.angles, raw_results)):
            if pred is None:
                continue
            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            raw_text = str(getattr(pred, "improved_tweet", ""))
            post_text = (
                strip_leading_numbering(raw_text)
                if strip_numbering
                else clean_tweet_text(raw_text)
            )
            if not post_text:
                continue

            angle_label = angle.split("—")[0].strip()
            val = PostValidator.validate_single(
                post_text,
                platform=target_platform,
                custom_max_chars=max_chars,
                strip_numbering=strip_numbering,
                banned_phrases=banned_phrases,
                register_pack=register_pack,
                warmth_level=warmth_level,
                language=language,
            )

            # One lightweight deterministic repair pass if a parallel angle overflowed/had preamble
            if not val.is_valid and repair_invalid:
                try:
                    repair_style = (
                        f"{style_text}\n\nCRITICAL REPAIR REQUIREMENT: {val.feedback_line()}"
                    )
                    if active_lm is not None:
                        with repair_lm_context(active_lm, idx + 1):
                            rep_pred = self.angle_drafter(
                                input_text=input_text,
                                angle=angle,
                                categories=formatted_cats,
                                style_examples=repair_style,
                                max_chars=max_chars,
                            )
                    else:
                        rep_pred = self.angle_drafter(
                            input_text=input_text,
                            angle=angle,
                            categories=formatted_cats,
                            style_examples=repair_style,
                            max_chars=max_chars,
                        )
                    self.last_usage = self.last_usage + extract_prediction_usage(
                        rep_pred
                    )
                    rep_raw = str(getattr(rep_pred, "improved_tweet", ""))
                    rep_text = (
                        strip_leading_numbering(rep_raw)
                        if strip_numbering
                        else clean_tweet_text(rep_raw)
                    )
                    rep_val = PostValidator.validate_single(
                        rep_text,
                        platform=target_platform,
                        custom_max_chars=max_chars,
                        strip_numbering=strip_numbering,
                        banned_phrases=banned_phrases,
                        register_pack=register_pack,
                        warmth_level=warmth_level,
                        language=language,
                    )
                    if rep_val.is_valid:
                        post_text = rep_text
                        val = rep_val
                except Exception:
                    pass

            candidates_meta.append(
                {
                    "angle": angle_label,
                    "draft": post_text,
                    "chars": f"{val.effective_length}/{max_chars}",
                    "valid": "yes" if val.is_valid else "no",
                }
            )
            if val.is_valid:
                valid_drafts.append((angle_label, post_text))
            elif not has_ai_preamble(post_text) and not find_banned_phrases(
                post_text, banned_phrases
            ):
                fallback_non_empty.append((angle_label, post_text))

        self.last_candidates = candidates_meta
        return candidates_meta, valid_drafts, fallback_non_empty

    def forward(
        self,
        input_text: str,
        categories: Sequence[Union[CategoryConfig, str]],
        style_examples: Optional[List[str]] = None,
        platform_context: str = "",
        max_chars: int = TWEET_MAX_LENGTH,
        counts_urls_as_23: bool = True,
        platform: Optional[PlatformProfile] = None,
        strip_numbering: bool = False,
        banned_phrases: Optional[Sequence[str]] = None,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Tuple[str, List[Dict[str, str]]]:
        target_platform = platform or PlatformProfile(
            id="x_single" if counts_urls_as_23 else "custom",
            name="Target Platform",
            short_label="Target",
            icon="",
            kind="multi" if strip_numbering else "single",
            max_chars=max_chars,
            counts_urls_as_23=counts_urls_as_23,
        )

        candidates_meta, valid_drafts, fallback_non_empty = self.draft_angles(
            input_text=input_text,
            categories=categories,
            style_examples=style_examples,
            platform_context=platform_context,
            max_chars=max_chars,
            counts_urls_as_23=counts_urls_as_23,
            platform=target_platform,
            strip_numbering=strip_numbering,
            repair_invalid=False,
            banned_phrases=banned_phrases,
            register_pack=register_pack,
            warmth_level=warmth_level,
            language=language,
        )

        pool = valid_drafts or fallback_non_empty
        if not pool:
            raise RuntimeError(
                "Parallel angle exploration produced no valid candidates."
            )

        if len(valid_drafts) == 1 and not fallback_non_empty:
            return valid_drafts[0][1], candidates_meta

        cat_configs = normalize_categories(categories)
        formatted_cats = format_categories_for_prompt(cat_configs)
        style_text = format_style_examples(
            style_examples, platform_context=platform_context
        )

        formatted_candidates = "\n\n---\n\n".join(
            f"[Angle {idx + 1}: {label}]\n{draft}"
            for idx, (label, draft) in enumerate(pool)
        )
        synth_pred = self.synthesizer(
            input_text=input_text,
            candidate_drafts=formatted_candidates,
            categories=formatted_cats,
            style_examples=style_text,
            max_chars=max_chars,
        )
        self.last_usage = self.last_usage + extract_prediction_usage(synth_pred)

        raw_best = str(getattr(synth_pred, "improved_tweet", ""))
        best_post = (
            strip_leading_numbering(raw_best)
            if strip_numbering
            else clean_tweet_text(raw_best)
        )
        best_val = PostValidator.validate_single(
            best_post,
            platform=target_platform,
            custom_max_chars=max_chars,
            strip_numbering=strip_numbering,
            banned_phrases=banned_phrases,
            register_pack=register_pack,
            warmth_level=warmth_level,
            language=language,
        )
        if best_val.is_valid:
            return best_post, candidates_meta

        if valid_drafts:
            return valid_drafts[0][1], candidates_meta

        raise RuntimeError(
            f"All parallel angle candidates violated platform constraints: {best_val.feedback_line()}"
        )


class PairwiseTournamentOptimizer:
    """
    Default v9 single-post workflow:
    1. Draft 3 distinct angles concurrently (dspy.Parallel)
    2. Enforce PostValidator hard gate (+ 1 lightweight repair if needed)
    3. Optional: include user's draft as a contender ONLY when `polish_draft=True`
    4. Run head-to-head Pairwise Tournament Judge (at most N-1 judge calls)
    5. Score the winning #1 post once for transparent category breakdown
    """

    def __init__(
        self,
        angle_explorer: ParallelAngleExplorerModule,
        pairwise_judge: PairwiseJudgeModule,
        evaluator: Optional[TweetEvaluatorModule],
        categories: Sequence[Union[CategoryConfig, str]],
        generator_lm: dspy.LM,
        evaluator_lm: dspy.LM,
        platform: Optional[PlatformProfile] = None,
        platform_context: str = "",
        adapter: Optional[Any] = None,
        style_examples: Optional[List[str]] = None,
        run_seed: int = 0,
        polish_draft: bool = False,
        banned_phrases: Optional[Sequence[str]] = None,
        pricing_map: Optional[Dict[str, ModelPricing]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ):
        self.angle_explorer = angle_explorer
        self.pairwise_judge = pairwise_judge
        self.evaluator = evaluator
        self.categories = normalize_categories(categories)
        self.generator_lm = generator_lm
        self.evaluator_lm = evaluator_lm
        self.platform = platform or get_platform_profile("x_single")
        self.platform_context = platform_context
        self.adapter = adapter
        self.style_examples = style_examples or []
        self.run_seed = run_seed
        self.polish_draft = polish_draft
        self.banned_phrases = list(banned_phrases) if banned_phrases else []
        self.pricing_map = pricing_map
        self.on_status = on_status
        self.register_pack = register_pack
        self.warmth_level = warmth_level
        self.language = language

    def _emit_status(self, message: str) -> None:
        if self.on_status is not None:
            self.on_status(message)

    def _ctx(self, lm: dspy.LM):
        if self.adapter is not None:
            return dspy.context(lm=lm, adapter=self.adapter, track_usage=True)
        return dspy.context(lm=lm, track_usage=True)

    def run(
        self,
        initial_text: str,
        *,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> PairwiseRunResult:
        initial_text = initial_text.strip()
        if should_stop is not None and should_stop():
            return PairwiseRunResult(
                best_content="",
                winner_index=0,
                candidates=[],
                matchups=[],
                evaluation=None,
                usage=TokenUsage(),
                generator_inputs={
                    "strategy": PAIRWISE_STRATEGY,
                    "platform": self.platform.id,
                    "polish_draft": self.polish_draft,
                    "contenders_count": 0,
                },
                evaluator_inputs={"original_text": initial_text, "matchups": []},
            )
        gen_lm = self.generator_lm.copy(
            temperature=GENERATOR_BASE_TEMPERATURE,
            rollout_id=self.run_seed * 10000 + 1,
        )
        eval_lm = self.evaluator_lm.copy()

        self._emit_status(
            f"⚡ Drafting 3 angles for {self.platform.short_label} in parallel..."
        )
        snap_gen = snapshot_lm_history(gen_lm)
        with self._ctx(gen_lm):
            candidates_meta, valid_drafts, _ = self.angle_explorer.draft_angles(
                input_text=initial_text,
                categories=self.categories,
                style_examples=self.style_examples,
                platform_context=self.platform_context,
                max_chars=self.platform.max_chars,
                counts_urls_as_23=self.platform.counts_urls_as_23,
                platform=self.platform,
                strip_numbering=False,
                repair_invalid=True,
                banned_phrases=self.banned_phrases,
                register_pack=self.register_pack,
                warmth_level=self.warmth_level,
                language=self.language,
            )
        gen_usage = collect_lm_history_usage(
            snap_gen,
            gen_lm,
            fallback_usage=self.angle_explorer.last_usage,
            pricing_map=self.pricing_map,
        )

        contenders: List[Dict[str, str]] = [
            c for c in candidates_meta if c.get("valid") == "yes"
        ]

        # Only include user's original draft when explicitly requested via "Polish existing draft"
        if self.polish_draft:
            orig_val = PostValidator.validate_single(
                initial_text,
                platform=self.platform,
                banned_phrases=self.banned_phrases,
            )
            if orig_val.is_valid:
                contenders.insert(
                    0,
                    {
                        "angle": "Original Draft",
                        "draft": initial_text,
                        "chars": f"{orig_val.effective_length}/{self.platform.max_chars}",
                        "valid": "yes",
                    },
                )

        if not contenders:
            raise RuntimeError(
                f"All 3 generated angles violated {self.platform.name} constraints."
            )

        matchups: List[PairwiseMatchup] = []
        champion_idx = 0
        eval_usage = TokenUsage()

        if len(contenders) > 1 and not (should_stop is not None and should_stop()):
            self._emit_status(
                f"⚖️ Running Pairwise Tournament across {len(contenders)} valid angles..."
            )
            snap_eval = snapshot_lm_history(eval_lm)
            judge_fallback_usage = TokenUsage()
            with self._ctx(eval_lm):
                for challenger_idx in range(1, len(contenders)):
                    if should_stop is not None and should_stop():
                        break
                    champ = contenders[champion_idx]
                    challenger = contenders[challenger_idx]
                    matchup = self.pairwise_judge(
                        original_text=initial_text,
                        candidate_a=champ["draft"],
                        candidate_b=challenger["draft"],
                        categories=self.categories,
                        platform_context=self.platform_context,
                        label_a=champ["angle"],
                        label_b=challenger["angle"],
                    )
                    judge_fallback_usage = (
                        judge_fallback_usage + self.pairwise_judge.last_usage
                    )
                    matchups.append(matchup)
                    if matchup.winner == "B":
                        champion_idx = challenger_idx
            eval_usage = eval_usage + collect_lm_history_usage(
                snap_eval,
                eval_lm,
                fallback_usage=judge_fallback_usage,
                pricing_map=self.pricing_map,
            )

        winner_post = contenders[champion_idx]["draft"]

        # Single final scorecard call on the champion so Studio displays category breakdown
        final_eval = None
        if self.evaluator is not None and not (should_stop is not None and should_stop()):
            self._emit_status("🧪 Scoring winning post against rubric...")
            snap_score = snapshot_lm_history(eval_lm)
            with self._ctx(eval_lm):
                final_eval = self.evaluator(
                    tweet_text=winner_post,
                    categories=self.categories,
                    original_text=initial_text,
                    current_best_tweet="",
                    platform_context=self.platform_context,
                )
            eval_usage = eval_usage + collect_lm_history_usage(
                snap_score,
                eval_lm,
                fallback_usage=self.evaluator.last_usage,
                pricing_map=self.pricing_map,
            )

        return PairwiseRunResult(
            best_content=winner_post,
            winner_index=champion_idx,
            candidates=contenders,
            matchups=matchups,
            evaluation=final_eval,
            usage=gen_usage + eval_usage,
            generator_inputs={
                "strategy": PAIRWISE_STRATEGY,
                "platform": self.platform.id,
                "polish_draft": self.polish_draft,
                "contenders_count": len(contenders),
            },
            evaluator_inputs={
                "original_text": initial_text,
                "winner_angle": contenders[champion_idx]["angle"],
                "matchups": [m.model_dump() for m in matchups],
            },
        )

    def execute(
        self,
        input_text: str,
        *,
        on_step: Optional[Callable[[OptimizationStepResult], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> OptimizationOutcome:
        """Unified `ContentOptimizer.execute()` delegating to `self.run()` with stage-level cancellation."""
        _ = on_step, on_token
        prev_status = self.on_status
        if on_status is not None:
            self.on_status = on_status
        stopped = False

        def _check_stop() -> bool:
            nonlocal stopped
            if should_stop is not None and should_stop():
                stopped = True
                return True
            return False

        try:
            if should_stop is not None:
                try:
                    sig = inspect.signature(self.run)
                    accepts_stop = "should_stop" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    accepts_stop = False
                if accepts_stop:
                    res = self.run(input_text, should_stop=_check_stop)
                else:
                    res = self.run(input_text)
            else:
                res = self.run(input_text)
        finally:
            if on_status is not None:
                self.on_status = prev_status
        outcome = outcome_from_pairwise_result(res)
        if stopped:
            outcome = outcome.model_copy(update={"early_stopped": True})
        return outcome
