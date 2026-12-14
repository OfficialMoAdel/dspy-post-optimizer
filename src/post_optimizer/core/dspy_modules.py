"""
DSPy 3.5 signatures and modules for v8 (Multi-Platform Social Content Optimizer):
- Platform-aware Single Post generation (dspy.Refine + dspy.streamify) & deterministic evaluation
- Platform-aware Multi-Part (X Thread / Instagram Carousel) planning, drafting, surgical refinement & evaluation
- Parallel Multi-Angle Hook / Draft Exploration (dspy.Parallel + dspy.MultiChainComparison)
- Smart Content Router (suggests best Anchor & Cascade platforms from raw notes)
- Parallel Cascade Repurposer (adapts winning Anchor post to other active platforms concurrently)
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import dspy

from post_optimizer.constants import (
    ERROR_EVALUATION,
    ERROR_GENERATION,
    EVALUATOR_MAX_RETRIES,
    HOOK_ANGLES,
    MAX_SCORE,
    MIN_SCORE,
    REFINE_MAX_ATTEMPTS,
    TWEET_MAX_LENGTH,
)
from post_optimizer.helpers import (
    clean_tweet_text,
    extract_prediction_usage,
    format_categories_for_prompt,
    format_evaluation_for_generator,
    format_failed_attempts,
    format_style_examples,
    format_thread_for_prompt,
    has_ai_preamble,
    normalize_categories,
    platform_effective_length,
    strip_leading_numbering,
    tweet_effective_length,
)
from post_optimizer.models import (
    CascadeDraft,
    CategoryConfig,
    CategoryEvaluation,
    EvaluationResult,
    FailedAttempt,
    PersonaPreset,
    PlatformProfile,
    RouteRecommendation,
    ThreadBeat,
    TokenUsage,
)
from post_optimizer.platforms import (
    build_platform_context_note,
    get_platform_profile,
)

# =============================================================================
# DSPy 3.5 Live Streaming Helper (dspy.streamify)
# =============================================================================


def run_with_optional_stream(
    module: dspy.Module,
    field_name: str,
    on_stream_chunk: Optional[Callable[[str], None]] = None,
    enable_streaming: bool = False,
    **kwargs: Any,
) -> dspy.Prediction:
    if (
        not enable_streaming
        or on_stream_chunk is None
        or not hasattr(dspy, "streamify")
    ):
        return module(**kwargs)

    try:
        from dspy.streaming import StreamListener, StreamResponse

        listener = StreamListener(signature_field_name=field_name)
        stream_fn = dspy.streamify(
            module,
            stream_listeners=[listener],
            async_streaming=False,
            include_final_prediction_in_output_stream=True,
        )

        buffer = ""
        final_pred: Optional[dspy.Prediction] = None

        for chunk in stream_fn(**kwargs):
            if isinstance(chunk, StreamResponse):
                piece = getattr(chunk, "chunk", "") or ""
                if piece:
                    buffer += piece
                    on_stream_chunk(buffer)
            elif isinstance(chunk, dspy.Prediction):
                final_pred = chunk

        if final_pred is not None:
            return final_pred
    except Exception:
        pass

    return module(**kwargs)


# =============================================================================
# Platform-Aware Reward Functions for dspy.Refine
# =============================================================================


def make_single_post_reward(
    max_chars: int = TWEET_MAX_LENGTH,
    counts_urls_as_23: bool = True,
    hook_fold_chars: Optional[int] = None,
) -> Callable[[dict, dspy.Prediction], float]:
    """Reward function enforcing platform character limit, clean output, and optional fold hook."""

    def _reward(args: dict, pred: dspy.Prediction) -> float:
        raw_text = getattr(pred, "improved_tweet", "")
        text = clean_tweet_text(str(raw_text))
        if not text:
            return 0.0
        if has_ai_preamble(text):
            return 0.1
        eff_len = tweet_effective_length(text, counts_urls_as_23=counts_urls_as_23)
        if eff_len > max_chars:
            overflow_ratio = min(1.0, (eff_len - max_chars) / max(1, max_chars))
            return max(0.2, 0.7 - overflow_ratio * 0.5)
        # Soft fold check for LinkedIn (210) / Instagram (125)
        if hook_fold_chars is not None:
            first_para = text.split("\n", 1)[0].strip()
            if len(first_para) > int(hook_fold_chars * 1.4):
                return 0.75
        return 1.0

    return _reward


def tweet_constraints_reward(args: dict, pred: dspy.Prediction) -> float:
    """Backwards-compatible reward function used by GEPA & default X single mode."""
    max_chars = int(args.get("max_chars", TWEET_MAX_LENGTH))
    counts_23 = bool(args.get("counts_urls_as_23", True))
    fold = args.get("hook_fold_chars")
    return make_single_post_reward(max_chars, counts_23, fold)(args, pred)


def thread_draft_reward(args: dict, pred: dspy.Prediction) -> float:
    tweets = getattr(pred, "tweets", None)
    beats = args.get("beats", [])
    max_chars = int(args.get("max_chars", TWEET_MAX_LENGTH))

    if not isinstance(tweets, list) or not tweets:
        return 0.0
    if beats and len(tweets) != len(beats):
        return 0.2

    valid_count = 0
    for raw in tweets:
        cleaned = strip_leading_numbering(str(raw))
        if not cleaned or has_ai_preamble(cleaned):
            continue
        if tweet_effective_length(cleaned, counts_urls_as_23=False) <= max_chars:
            valid_count += 1

    return valid_count / len(tweets)


def surgical_tweet_reward(args: dict, pred: dspy.Prediction) -> float:
    raw = getattr(pred, "refined_tweet", "")
    max_chars = int(args.get("max_chars", TWEET_MAX_LENGTH))
    cleaned = strip_leading_numbering(str(raw))

    if not cleaned:
        return 0.0
    if has_ai_preamble(cleaned):
        return 0.1
    eff_len = tweet_effective_length(cleaned, counts_urls_as_23=False)
    if eff_len > max_chars:
        overflow_ratio = min(1.0, (eff_len - max_chars) / max(1, max_chars))
        return max(0.2, 0.7 - overflow_ratio * 0.5)
    return 1.0


# =============================================================================
# Smart Content Router (Suggests Best Anchor & Cascade Platforms)
# =============================================================================


class ContentRouter(dspy.Signature):
    """Analyze input_text and recommend the best Anchor platform to optimize first,
    plus the best secondary Cascade platforms to repurpose into, choosing ONLY from
    the provided active_platforms list. Consider depth, step count, visual potential,
    and persona goals."""

    input_text: str = dspy.InputField(desc="Raw idea, notes, offer, or draft")
    active_platforms: List[str] = dspy.InputField(
        desc="Allowed platform IDs with descriptions"
    )
    persona_context: str = dspy.InputField(desc="Author's voice/goal persona")
    recommended_anchor: str = dspy.OutputField(
        desc="EXACT platform ID from active_platforms to start optimizing first (e.g. 'linkedin_post', 'x_single', 'facebook_post')"
    )
    recommended_cascade: List[str] = dspy.OutputField(
        desc="List of 1-3 EXACT platform IDs from active_platforms to repurpose into after the anchor"
    )
    suggested_parts: int = dspy.OutputField(
        desc="Recommended number of tweets/slides (3 to 7) if a multi-part format is chosen"
    )
    reasoning: str = dspy.OutputField(
        desc="Concise 2-3 sentence explanation in the same language as input_text explaining why this distribution fits best"
    )


class ContentRouterModule(dspy.Module):
    """1-call lightweight router that recommends Anchor + Cascade platforms."""

    def __init__(self):
        super().__init__()
        self.route = dspy.ChainOfThought(ContentRouter)
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        input_text: str,
        active_platform_ids: List[str],
        persona: PersonaPreset,
    ) -> RouteRecommendation:
        self.last_usage = TokenUsage()
        allowed_desc = [
            f"{pid}: {get_platform_profile(pid).name} ({get_platform_profile(pid).kind}, max {get_platform_profile(pid).max_chars} chars)"
            for pid in active_platform_ids
        ]
        res = self.route(
            input_text=input_text,
            active_platforms=allowed_desc,
            persona_context=f"{persona.label} — {persona.description}",
        )
        self.last_usage = extract_prediction_usage(res)

        raw_anchor = (getattr(res, "recommended_anchor", "") or "").strip().lower()
        anchor = (
            raw_anchor if raw_anchor in active_platform_ids else active_platform_ids[0]
        )

        raw_cascade = getattr(res, "recommended_cascade", []) or []
        cascade = [
            str(p).strip().lower()
            for p in raw_cascade
            if str(p).strip().lower() in active_platform_ids
            and str(p).strip().lower() != anchor
        ]
        if not cascade:
            cascade = [p for p in active_platform_ids if p != anchor][:2]

        try:
            parts = max(3, min(8, int(getattr(res, "suggested_parts", 5))))
        except Exception:
            parts = 5

        reasoning = (getattr(res, "reasoning", "") or "").strip()
        return RouteRecommendation(
            recommended_anchor=anchor,
            recommended_cascade=cascade,
            suggested_parts=parts,
            reasoning=reasoning
            or f"Recommended starting with {get_platform_profile(anchor).name}.",
        )


# =============================================================================
# Parallel Cascade Repurposer (Anchor -> Other Active Platforms via dspy.Parallel)
# =============================================================================


class SinglePlatformRepurpose(dspy.Signature):
    """Adapt the winning anchor_content into a native, high-performing post for the target
    platform described in platform_rules. Preserve all real facts from anchor_content and
    original_concept (never invent facts). Respect target character limit, fold hook, tone,
    and output language. Output ONLY the final post text in adapted_content."""

    original_concept: str = dspy.InputField(
        desc="Original raw idea for factual grounding"
    )
    source_platform: str = dspy.InputField(
        desc="Platform where anchor_content was created"
    )
    anchor_content: str = dspy.InputField(
        desc="Approved winning content from the anchor platform"
    )
    platform_rules: str = dspy.InputField(
        desc="Target platform rules, max_chars, fold limit, persona, and language"
    )
    style_examples: str = dspy.InputField(
        desc="Optional examples of the author's real voice"
    )
    adapted_content: str = dspy.OutputField(
        desc="ONLY the adapted post text tailored natively to the target platform"
    )
    visual_suggestion: str = dspy.OutputField(
        desc="Short 1-sentence visual/image idea if target is Instagram or Facebook (empty string otherwise)"
    )


class MultiPartPlatformRepurpose(dspy.Signature):
    """Adapt the winning anchor_content into a cohesive multi-part X Thread or Instagram Carousel
    following platform_rules. Preserve all real facts (never invent). Do NOT include numbering
    like '1/5' or 'Slide 1:' inside items. Every item MUST stay strictly <= max_chars."""

    original_concept: str = dspy.InputField(
        desc="Original raw idea for factual grounding"
    )
    source_platform: str = dspy.InputField(
        desc="Platform where anchor_content was created"
    )
    anchor_content: str = dspy.InputField(
        desc="Approved winning content from the anchor platform"
    )
    target_parts: int = dspy.InputField(
        desc="Exact number of tweets or slides to produce"
    )
    max_chars: int = dspy.InputField(desc="Hard max character count per tweet or slide")
    platform_rules: str = dspy.InputField(
        desc="Target platform rules, persona, and output language"
    )
    style_examples: str = dspy.InputField(
        desc="Optional examples of the author's real voice"
    )
    parts: List[str] = dspy.OutputField(
        desc="Ordered list of exactly target_parts concise strings, each <= max_chars, no numbering prefix"
    )
    visual_suggestion: str = dspy.OutputField(
        desc="Short 1-sentence visual/design direction if target is Instagram Carousel (empty string otherwise)"
    )


class CascadeRepurposerModule(dspy.Module):
    """Repurposes an approved Anchor post into multiple target platforms concurrently via dspy.Parallel."""

    def __init__(self):
        super().__init__()
        self.single_adapter = dspy.ChainOfThought(SinglePlatformRepurpose)
        self.multi_adapter = dspy.ChainOfThought(MultiPartPlatformRepurpose)
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        original_concept: str,
        source_platform: PlatformProfile,
        anchor_content: Union[str, List[str]],
        target_platform_ids: List[str],
        persona: PersonaPreset,
        language: str = "auto",
        style_examples: Optional[List[str]] = None,
        target_parts: int = 5,
    ) -> List[CascadeDraft]:
        self.last_usage = TokenUsage()
        if not target_platform_ids:
            return []

        anchor_str = (
            format_thread_for_prompt(
                anchor_content, item_label=source_platform.item_label
            )
            if isinstance(anchor_content, list)
            else str(anchor_content)
        )
        style_text = format_style_examples(style_examples)

        exec_pairs = []
        target_profiles: List[PlatformProfile] = []
        for pid in target_platform_ids:
            prof = get_platform_profile(pid)
            target_profiles.append(prof)
            rules = build_platform_context_note(prof, persona, language=language)

            if prof.kind == "multi":
                per_item_budget = (
                    prof.max_chars - 7 if prof.id == "x_thread" else prof.max_chars
                )
                ex = dspy.Example(
                    original_concept=original_concept,
                    source_platform=source_platform.name,
                    anchor_content=anchor_str,
                    target_parts=target_parts,
                    max_chars=per_item_budget,
                    platform_rules=rules,
                    style_examples=style_text,
                ).with_inputs(
                    "original_concept",
                    "source_platform",
                    "anchor_content",
                    "target_parts",
                    "max_chars",
                    "platform_rules",
                    "style_examples",
                )
                exec_pairs.append((self.multi_adapter, ex))
            else:
                ex = dspy.Example(
                    original_concept=original_concept,
                    source_platform=source_platform.name,
                    anchor_content=anchor_str,
                    platform_rules=rules,
                    style_examples=style_text,
                ).with_inputs(
                    "original_concept",
                    "source_platform",
                    "anchor_content",
                    "platform_rules",
                    "style_examples",
                )
                exec_pairs.append((self.single_adapter, ex))

        parallel = dspy.Parallel(
            num_threads=min(4, len(exec_pairs)),
            max_errors=max(1, len(exec_pairs) - 1),
            provide_traceback=False,
        )
        raw_results = parallel(exec_pairs)

        drafts: List[CascadeDraft] = []
        for prof, pred in zip(target_profiles, raw_results):
            if pred is None:
                continue
            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            visual = (getattr(pred, "visual_suggestion", "") or "").strip()

            if prof.kind == "multi":
                raw_parts = getattr(pred, "parts", None) or []
                cleaned_parts = [
                    strip_leading_numbering(str(p)) for p in raw_parts if str(p).strip()
                ]
                if not cleaned_parts:
                    continue
                drafts.append(
                    CascadeDraft(
                        platform_id=prof.id,
                        platform_label=prof.name,
                        kind="multi",
                        content=cleaned_parts,
                        visual_suggestion=visual,
                        language=language,
                        char_info=f"{len(cleaned_parts)} {prof.item_label.lower()}s",
                    )
                )
            else:
                text = clean_tweet_text(str(getattr(pred, "adapted_content", "")))
                if not text:
                    continue
                eff = platform_effective_length(text, prof)
                drafts.append(
                    CascadeDraft(
                        platform_id=prof.id,
                        platform_label=prof.name,
                        kind="single",
                        content=text,
                        visual_suggestion=visual,
                        language=language,
                        char_info=f"{eff}/{prof.max_chars} chars",
                    )
                )

        return drafts


# =============================================================================
# Parallel Multi-Angle Explorer (dspy.Parallel + dspy.MultiChainComparison)
# =============================================================================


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
        desc="ONLY the drafted post/hook text, strictly <= max_chars, no quotes or numbering"
    )


class AngleSynthesis(dspy.Signature):
    """Compare the candidate drafts produced from different angles and synthesize the single
    strongest, punchiest, most human post/hook. Preserve all real facts from input_text,
    avoid AI clichés, and strictly obey max_chars. Output ONLY the winning text."""

    input_text: str = dspy.InputField(desc="Original concept or hook beat")
    categories: List[str] = dspy.InputField(
        desc="Numbered evaluation criteria and weights"
    )
    max_chars: int = dspy.InputField(desc="Hard maximum effective character count")
    improved_tweet: str = dspy.OutputField(
        desc="ONLY the single best synthesized post/hook text, strictly <= max_chars, no quotes or numbering"
    )


class ParallelAngleExplorerModule(dspy.Module):
    """Runs 3 creative angles concurrently via dspy.Parallel, then synthesizes via dspy.MultiChainComparison."""

    def __init__(self, angles: Optional[List[str]] = None):
        super().__init__()
        self.angles = angles or list(HOOK_ANGLES)
        self.angle_drafter = dspy.ChainOfThought(AngleTweetDraft)
        self.last_usage: TokenUsage = TokenUsage()
        self.last_candidates: List[Dict[str, str]] = []

    def forward(
        self,
        input_text: str,
        categories: Sequence[Union[CategoryConfig, str]],
        style_examples: Optional[List[str]] = None,
        platform_context: str = "",
        max_chars: int = TWEET_MAX_LENGTH,
        counts_urls_as_23: bool = True,
    ) -> Tuple[str, List[Dict[str, str]]]:
        self.last_usage = TokenUsage()
        self.last_candidates = []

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
        )
        raw_results = parallel(exec_pairs)

        valid_preds: List[dspy.Prediction] = []
        candidates_meta: List[Dict[str, str]] = []
        for angle, pred in zip(self.angles, raw_results):
            if pred is None:
                continue
            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            tweet_text = strip_leading_numbering(
                str(getattr(pred, "improved_tweet", ""))
            )
            if not tweet_text or has_ai_preamble(tweet_text):
                continue
            pred.improved_tweet = tweet_text
            if not hasattr(pred, "rationale"):
                pred.rationale = getattr(
                    pred, "reasoning", f"Drafted with angle: {angle}"
                )
            valid_preds.append(pred)
            eff = tweet_effective_length(
                tweet_text, counts_urls_as_23=counts_urls_as_23
            )
            candidates_meta.append(
                {
                    "angle": angle.split("—")[0].strip(),
                    "draft": tweet_text,
                    "chars": f"{eff}/{max_chars}",
                }
            )

        self.last_candidates = candidates_meta

        if not valid_preds:
            raise RuntimeError(
                "Parallel angle exploration produced no valid candidates."
            )

        if len(valid_preds) == 1:
            return valid_preds[0].improved_tweet, candidates_meta

        synthesizer = dspy.MultiChainComparison(AngleSynthesis, M=len(valid_preds))
        synth_pred = synthesizer(
            completions=valid_preds,
            input_text=input_text,
            categories=formatted_cats,
            max_chars=max_chars,
        )
        self.last_usage = self.last_usage + extract_prediction_usage(synth_pred)

        best_tweet = strip_leading_numbering(
            str(getattr(synth_pred, "improved_tweet", ""))
        )
        if (
            best_tweet
            and not has_ai_preamble(best_tweet)
            and tweet_effective_length(best_tweet, counts_urls_as_23=counts_urls_as_23)
            <= max_chars
        ):
            return best_tweet, candidates_meta

        for pred in valid_preds:
            if (
                tweet_effective_length(
                    pred.improved_tweet, counts_urls_as_23=counts_urls_as_23
                )
                <= max_chars
            ):
                return pred.improved_tweet, candidates_meta

        return valid_preds[0].improved_tweet, candidates_meta


# =============================================================================
# Single Post Signatures & Modules (100% compatible with v7 GEPA JSON profiles)
# =============================================================================


class TweetGenerator(dspy.Signature):
    """Write or improve a social media post that preserves the core meaning of input_text,
    follows all platform rules, persona, and language directives in style_examples, maximizes
    the listed evaluation categories, avoids repeating failed attempts, and strictly obeys
    the target platform's character limit. Output ONLY the final post text."""

    input_text: str = dspy.InputField(
        desc="Original concept or draft to turn into a strong post"
    )
    categories: List[str] = dspy.InputField(
        desc="Numbered evaluation criteria and their weights"
    )
    current_tweet: str = dspy.InputField(
        desc="Current best post version (empty on first generation)"
    )
    previous_evaluation: str = dspy.InputField(
        desc="Detailed scores and reasoning for current_tweet"
    )
    failed_attempts: str = dspy.InputField(
        desc="Recent rejected attempts and why they failed; take a genuinely different angle"
    )
    style_examples: str = dspy.InputField(
        desc="Platform rules, persona, language, and optional author style examples"
    )
    improved_tweet: str = dspy.OutputField(
        desc="ONLY the final post text obeying the platform's character limit, no quotes or preamble"
    )


class TweetEvaluator(dspy.Signature):
    """Critically evaluate tweet_text against each numbered category for the target platform.
    Compare fairly against current_best_tweet when provided, ensure semantic fidelity to original_text,
    penalize generic AI phrasing, and return one CategoryEvaluation per category in the exact same order.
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
    evaluations: List[CategoryEvaluation] = dspy.OutputField(
        desc=f"Exactly one CategoryEvaluation per input category in order, with concrete reasoning and integer score ({MIN_SCORE}-{MAX_SCORE})"
    )


class TweetGeneratorModule(dspy.Module):
    """Platform-aware Single Post generator with live dspy.streamify and dspy.Refine fallback."""

    def __init__(
        self,
        refine_attempts: int = REFINE_MAX_ATTEMPTS,
        platform: Optional[PlatformProfile] = None,
    ):
        super().__init__()
        self.platform = platform or get_platform_profile("x_single")
        self.base_generate = dspy.ChainOfThought(TweetGenerator)
        self.refine_attempts = refine_attempts
        self._reward_fn = make_single_post_reward(
            max_chars=self.platform.max_chars,
            counts_urls_as_23=self.platform.counts_urls_as_23,
            hook_fold_chars=self.platform.hook_fold_chars,
        )
        self.generate = dspy.Refine(
            module=self.base_generate,
            N=refine_attempts,
            reward_fn=self._reward_fn,
            threshold=1.0,
        )
        self.last_usage: TokenUsage = TokenUsage()

    def rebuild_refine(self) -> None:
        self.generate = dspy.Refine(
            module=self.base_generate,
            N=self.refine_attempts,
            reward_fn=self._reward_fn,
            threshold=1.0,
        )

    def forward(
        self,
        input_text: str,
        categories: Sequence[Union[CategoryConfig, str]],
        current_tweet: str = "",
        previous_evaluation: Optional[EvaluationResult] = None,
        failed_attempts: Optional[List[FailedAttempt]] = None,
        style_examples: Optional[List[str]] = None,
        platform_context: str = "",
        on_stream_chunk: Optional[Callable[[str], None]] = None,
        enable_streaming: bool = False,
    ) -> str:
        self.last_usage = TokenUsage()
        try:
            cat_configs = normalize_categories(categories)
            call_kwargs = dict(
                input_text=input_text,
                categories=format_categories_for_prompt(cat_configs),
                current_tweet=current_tweet,
                previous_evaluation=format_evaluation_for_generator(
                    previous_evaluation
                ),
                failed_attempts=format_failed_attempts(failed_attempts or []),
                style_examples=format_style_examples(
                    style_examples, platform_context=platform_context
                ),
            )

            if enable_streaming and on_stream_chunk is not None:
                streamed_pred = run_with_optional_stream(
                    self.base_generate,
                    field_name="improved_tweet",
                    on_stream_chunk=on_stream_chunk,
                    enable_streaming=True,
                    **call_kwargs,
                )
                self.last_usage = self.last_usage + extract_prediction_usage(
                    streamed_pred
                )
                if self._reward_fn({}, streamed_pred) >= 1.0:
                    post = clean_tweet_text(streamed_pred.improved_tweet)
                    if post:
                        return post

            result = self.generate(**call_kwargs)
            self.last_usage = self.last_usage + extract_prediction_usage(result)
            post = clean_tweet_text(result.improved_tweet)
            if not post:
                raise ValueError("Generator returned empty content")
            return post
        except Exception as e:
            raise RuntimeError(f"{ERROR_GENERATION}: {str(e)}") from e


class TweetEvaluatorModule(dspy.Module):
    """Deterministic, weighted structured evaluation with strict validation."""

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
    ) -> EvaluationResult:
        self.last_usage = TokenUsage()
        cat_configs = normalize_categories(categories)
        formatted_cats = format_categories_for_prompt(cat_configs)
        weights = [cat.weight for cat in cat_configs]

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
                        )
                else:
                    result = self.evaluate(
                        original_text=original_text,
                        current_best_tweet=current_best_tweet,
                        tweet_text=tweet_text,
                        categories=formatted_cats,
                    )

                self.last_usage = self.last_usage + extract_prediction_usage(result)
                raw_evals = result.evaluations
                if not raw_evals or len(raw_evals) != len(cat_configs):
                    raise ValueError(
                        f"Expected {len(cat_configs)} category evaluations, got {len(raw_evals) if raw_evals else 0}"
                    )

                validated: List[CategoryEvaluation] = []
                for cat, ev in zip(cat_configs, raw_evals):
                    score = max(MIN_SCORE, min(MAX_SCORE, int(ev.score)))
                    reasoning = (ev.reasoning or "").strip() or "No reasoning provided."
                    validated.append(
                        CategoryEvaluation(
                            category=cat.name,
                            reasoning=reasoning,
                            score=score,
                        )
                    )

                return EvaluationResult(evaluations=validated, weights=weights)
            except Exception as e:
                last_error = e

        raise RuntimeError(
            f"{ERROR_EVALUATION} after {self.max_retries + 1} attempts: {last_error}"
        )


# =============================================================================
# Multi-Part (X Thread & Instagram Carousel) Signatures & Modules
# =============================================================================


class ThreadOutline(dspy.Signature):
    """Break input_text into a tightly connected multi-part outline (Beat Sheet) for an X Thread
    or Instagram Carousel, obeying platform rules and language in style_examples.
    Item 0 MUST have role='hook' (curiosity gap or cover headline).
    Middle items MUST have role='body' or 'transition', each covering ONE focused idea.
    The final item MUST have role='payoff' delivering on the hook's promise + CTA."""

    input_text: str = dspy.InputField(
        desc="Raw concept, notes, or offer to structure into parts"
    )
    target_length: int = dspy.InputField(desc="Exact number of tweets or slides")
    categories: List[str] = dspy.InputField(
        desc="Numbered evaluation criteria and weights"
    )
    style_examples: str = dspy.InputField(
        desc="Platform rules, persona, language, and optional author style examples"
    )
    beats: List[ThreadBeat] = dspy.OutputField(
        desc="Ordered list of exactly target_length ThreadBeat objects with sequential 0-based index"
    )


class ThreadDrafter(dspy.Signature):
    """Write a complete, cohesive X Thread or Instagram Carousel following the provided Beat Sheet
    and platform rules/language in style_examples. Do NOT include numbering like '1/5' or 'Slide 1:'.
    Every item MUST strictly stay within max_chars."""

    input_text: str = dspy.InputField(desc="Original source material")
    beats: List[ThreadBeat] = dspy.InputField(
        desc="Ordered beat sheet to follow strictly"
    )
    max_chars: int = dspy.InputField(
        desc="Hard maximum effective character count per part"
    )
    style_examples: str = dspy.InputField(
        desc="Platform rules, persona, language, and optional author style examples"
    )
    tweets: List[str] = dspy.OutputField(
        desc="List of strings matching beats in exact order, each <= max_chars, no numbering prefix"
    )


class SurgicalTweetRefiner(dspy.Signature):
    """Rewrite ONLY target_tweet (a single tweet or carousel slide) inside an existing multi-part
    post to address the critique, while preserving seamless continuity with prev_tweet and next_tweet.
    Obey platform rules and language in style_examples. Avoid repeating failed_attempts.
    Output ONLY the rewritten text with no numbering."""

    original_text: str = dspy.InputField(
        desc="Original source concept for factual fidelity"
    )
    beat: ThreadBeat = dspy.InputField(
        desc="Structural role and transition goal for this specific part"
    )
    prev_tweet: str = dspy.InputField(
        desc="Immediately preceding part (or start marker)"
    )
    target_tweet: str = dspy.InputField(
        desc="Current version of the part being improved"
    )
    next_tweet: str = dspy.InputField(desc="Immediately following part (or end marker)")
    critique: str = dspy.InputField(
        desc="Specific critique explaining what is weak about target_tweet"
    )
    failed_attempts: str = dspy.InputField(
        desc="Previously rejected rewrites for this part to avoid"
    )
    style_examples: str = dspy.InputField(
        desc="Platform rules, persona, language, and optional author style examples"
    )
    max_chars: int = dspy.InputField(
        desc="Hard maximum effective character count for this part"
    )
    refined_tweet: str = dspy.OutputField(
        desc="ONLY the rewritten part text, strictly <= max_chars, no quotes or numbering"
    )


class ThreadEvaluator(dspy.Signature):
    """Evaluate a complete multi-part post (X Thread or Instagram Carousel) across the numbered
    categories, checking hook strength, part-to-part transitions, pacing, and payoff fidelity.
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


class ThreadOutlineModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.plan = dspy.ChainOfThought(ThreadOutline)
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        input_text: str,
        target_length: int,
        categories: Sequence[Union[CategoryConfig, str]],
        style_examples: Optional[List[str]] = None,
        platform_context: str = "",
    ) -> List[ThreadBeat]:
        self.last_usage = TokenUsage()
        cat_configs = normalize_categories(categories)
        result = self.plan(
            input_text=input_text,
            target_length=target_length,
            categories=format_categories_for_prompt(cat_configs),
            style_examples=format_style_examples(
                style_examples, platform_context=platform_context
            ),
        )
        self.last_usage = extract_prediction_usage(result)
        beats: List[ThreadBeat] = list(result.beats or [])
        if len(beats) < 2:
            raise RuntimeError("ThreadOutlineModule returned fewer than 2 beats.")

        normalized: List[ThreadBeat] = []
        limit = min(len(beats), target_length)
        for idx, beat in enumerate(beats[:limit]):
            role = beat.role
            if idx == 0:
                role = "hook"
            elif idx == limit - 1:
                role = "payoff"
            normalized.append(
                ThreadBeat(
                    index=idx,
                    role=role,
                    key_point=beat.key_point.strip(),
                    transition_goal=beat.transition_goal.strip(),
                )
            )
        return normalized


class ThreadDrafterModule(dspy.Module):
    def __init__(self, refine_attempts: int = REFINE_MAX_ATTEMPTS):
        super().__init__()
        self.base_draft = dspy.ChainOfThought(ThreadDrafter)
        self.refine_attempts = refine_attempts
        self.draft = dspy.Refine(
            module=self.base_draft,
            N=refine_attempts,
            reward_fn=thread_draft_reward,
            threshold=1.0,
        )
        self.last_usage: TokenUsage = TokenUsage()

    def rebuild_refine(self) -> None:
        self.draft = dspy.Refine(
            module=self.base_draft,
            N=self.refine_attempts,
            reward_fn=thread_draft_reward,
            threshold=1.0,
        )

    def forward(
        self,
        input_text: str,
        beats: List[ThreadBeat],
        max_chars: int = TWEET_MAX_LENGTH,
        style_examples: Optional[List[str]] = None,
        platform_context: str = "",
    ) -> List[str]:
        self.last_usage = TokenUsage()
        result = self.draft(
            input_text=input_text,
            beats=beats,
            max_chars=max_chars,
            style_examples=format_style_examples(
                style_examples, platform_context=platform_context
            ),
        )
        self.last_usage = extract_prediction_usage(result)
        cleaned = [
            strip_leading_numbering(str(t))
            for t in (result.tweets or [])
            if str(t).strip()
        ]
        if len(cleaned) < 2:
            raise RuntimeError(
                "ThreadDrafterModule failed to generate a valid multi-part post."
            )
        return cleaned


class SurgicalTweetRefinerModule(dspy.Module):
    def __init__(self, refine_attempts: int = REFINE_MAX_ATTEMPTS):
        super().__init__()
        self.base_refine = dspy.ChainOfThought(SurgicalTweetRefiner)
        self.refine_attempts = refine_attempts
        self.refine = dspy.Refine(
            module=self.base_refine,
            N=refine_attempts,
            reward_fn=surgical_tweet_reward,
            threshold=1.0,
        )
        self.last_usage: TokenUsage = TokenUsage()

    def rebuild_refine(self) -> None:
        self.refine = dspy.Refine(
            module=self.base_refine,
            N=self.refine_attempts,
            reward_fn=surgical_tweet_reward,
            threshold=1.0,
        )

    def forward(
        self,
        original_text: str,
        beat: ThreadBeat,
        prev_tweet: str,
        target_tweet: str,
        next_tweet: str,
        critique: str,
        failed_attempts: Optional[List[FailedAttempt]] = None,
        style_examples: Optional[List[str]] = None,
        platform_context: str = "",
        max_chars: int = TWEET_MAX_LENGTH,
        on_stream_chunk: Optional[Callable[[str], None]] = None,
        enable_streaming: bool = False,
    ) -> str:
        self.last_usage = TokenUsage()
        call_kwargs = dict(
            original_text=original_text,
            beat=beat,
            prev_tweet=prev_tweet,
            target_tweet=target_tweet,
            next_tweet=next_tweet,
            critique=critique,
            failed_attempts=format_failed_attempts(failed_attempts or []),
            style_examples=format_style_examples(
                style_examples, platform_context=platform_context
            ),
            max_chars=max_chars,
        )

        if enable_streaming and on_stream_chunk is not None:
            streamed_pred = run_with_optional_stream(
                self.base_refine,
                field_name="refined_tweet",
                on_stream_chunk=on_stream_chunk,
                enable_streaming=True,
                **call_kwargs,
            )
            self.last_usage = self.last_usage + extract_prediction_usage(streamed_pred)
            if surgical_tweet_reward({"max_chars": max_chars}, streamed_pred) >= 1.0:
                refined = strip_leading_numbering(streamed_pred.refined_tweet)
                if refined:
                    return refined

        result = self.refine(**call_kwargs)
        self.last_usage = self.last_usage + extract_prediction_usage(result)
        refined = strip_leading_numbering(result.refined_tweet)
        if not refined:
            raise RuntimeError("SurgicalTweetRefinerModule returned empty text.")
        return refined


class ThreadEvaluatorModule(dspy.Module):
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
                        )
                else:
                    result = self.evaluate(
                        original_text=original_text,
                        current_best_thread=formatted_best,
                        candidate_thread=formatted_candidate,
                        tweet_count=tweet_count,
                        categories=formatted_cats,
                    )

                self.last_usage = self.last_usage + extract_prediction_usage(result)
                raw_evals = result.evaluations
                if not raw_evals or len(raw_evals) != len(cat_configs):
                    raise ValueError(
                        f"Expected {len(cat_configs)} evaluations, got {len(raw_evals) if raw_evals else 0}"
                    )

                validated: List[CategoryEvaluation] = []
                for cat, ev in zip(cat_configs, raw_evals):
                    score = max(MIN_SCORE, min(MAX_SCORE, int(ev.score)))
                    reasoning = (ev.reasoning or "").strip() or "No reasoning provided."
                    validated.append(
                        CategoryEvaluation(
                            category=cat.name,
                            reasoning=reasoning,
                            score=score,
                        )
                    )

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
