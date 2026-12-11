"""
DSPy 3.5 signatures and modules for v7:
- Live Streaming via dspy.streamify (sync generator + StreamListener) with Refine fallback
- Single Tweet generation (dspy.Refine) & deterministic evaluation
- Parallel Multi-Angle Hook / Draft Exploration (dspy.Parallel + dspy.MultiChainComparison)
- Surgical Thread planning, drafting, single-tweet refinement & thread evaluation
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import dspy
from constants import (
    ERROR_EVALUATION,
    ERROR_GENERATION,
    EVALUATOR_MAX_RETRIES,
    HOOK_ANGLES,
    MAX_SCORE,
    MIN_SCORE,
    REFINE_MAX_ATTEMPTS,
    TWEET_MAX_LENGTH,
)
from helpers import (
    clean_tweet_text,
    extract_prediction_usage,
    format_categories_for_prompt,
    format_evaluation_for_generator,
    format_failed_attempts,
    format_style_examples,
    format_thread_for_prompt,
    has_ai_preamble,
    normalize_categories,
    strip_leading_numbering,
    tweet_effective_length,
)
from models import (
    CategoryConfig,
    CategoryEvaluation,
    EvaluationResult,
    FailedAttempt,
    ThreadBeat,
    TokenUsage,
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
    """
    Execute a DSPy module using `dspy.streamify(..., async_streaming=False)` when streaming is enabled.
    Emits accumulated text chunks to `on_stream_chunk(text)` for live Streamlit rendering.
    Falls back seamlessly to a standard synchronous call if streaming is unavailable or fails.
    """
    if not enable_streaming or on_stream_chunk is None or not hasattr(dspy, "streamify"):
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

    # Fallback: run normally without streaming
    return module(**kwargs)


# =============================================================================
# Reward Functions for dspy.Refine
# =============================================================================

def tweet_constraints_reward(args: dict, pred: dspy.Prediction) -> float:
    raw_tweet = getattr(pred, "improved_tweet", "")
    max_chars = int(args.get("max_chars", TWEET_MAX_LENGTH))
    tweet = clean_tweet_text(str(raw_tweet))
    if not tweet:
        return 0.0
    if has_ai_preamble(tweet):
        return 0.1
    eff_len = tweet_effective_length(tweet)
    if eff_len > max_chars:
        overflow_ratio = min(1.0, (eff_len - max_chars) / max_chars)
        return max(0.2, 0.7 - overflow_ratio * 0.5)
    return 1.0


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
        if tweet_effective_length(cleaned) <= max_chars:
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
    eff_len = tweet_effective_length(cleaned)
    if eff_len > max_chars:
        overflow_ratio = min(1.0, (eff_len - max_chars) / max_chars)
        return max(0.2, 0.7 - overflow_ratio * 0.5)
    return 1.0


# =============================================================================
# Parallel Multi-Angle Explorer (dspy.Parallel + dspy.MultiChainComparison)
# =============================================================================

class AngleTweetDraft(dspy.Signature):
    """Draft a sharp X post or thread hook from input_text using the specified creative angle.
    Stay faithful to the facts in input_text, avoid AI clichés, and stay strictly <= max_chars.
    Output ONLY the tweet text."""

    input_text: str = dspy.InputField(desc="Original concept, notes, or hook beat")
    angle: str = dspy.InputField(desc="Specific creative angle to explore")
    categories: List[str] = dspy.InputField(desc="Numbered evaluation criteria and weights")
    style_examples: str = dspy.InputField(desc="Optional examples of the author's writing voice")
    max_chars: int = dspy.InputField(desc="Hard maximum effective character count")
    improved_tweet: str = dspy.OutputField(
        desc="ONLY the drafted tweet text, strictly <= max_chars, no quotes or numbering"
    )


class AngleSynthesis(dspy.Signature):
    """Compare the candidate drafts produced from different angles and synthesize the single
    strongest, punchiest, most human X post/hook. Preserve all real facts from input_text,
    avoid AI clichés, and strictly obey max_chars. Output ONLY the winning tweet text."""

    input_text: str = dspy.InputField(desc="Original concept or hook beat")
    categories: List[str] = dspy.InputField(desc="Numbered evaluation criteria and weights")
    max_chars: int = dspy.InputField(desc="Hard maximum effective character count")
    improved_tweet: str = dspy.OutputField(
        desc="ONLY the single best synthesized tweet text, strictly <= max_chars, no quotes or numbering"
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
        max_chars: int = TWEET_MAX_LENGTH,
    ) -> Tuple[str, List[Dict[str, str]]]:
        self.last_usage = TokenUsage()
        self.last_candidates = []

        cat_configs = normalize_categories(categories)
        formatted_cats = format_categories_for_prompt(cat_configs)
        style_text = format_style_examples(style_examples)

        exec_pairs = []
        for angle in self.angles:
            example = dspy.Example(
                input_text=input_text,
                angle=angle,
                categories=formatted_cats,
                style_examples=style_text,
                max_chars=max_chars,
            ).with_inputs("input_text", "angle", "categories", "style_examples", "max_chars")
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
            tweet_text = strip_leading_numbering(str(getattr(pred, "improved_tweet", "")))
            if not tweet_text or has_ai_preamble(tweet_text):
                continue
            pred.improved_tweet = tweet_text
            if not hasattr(pred, "rationale"):
                pred.rationale = getattr(pred, "reasoning", f"Drafted with angle: {angle}")
            valid_preds.append(pred)
            candidates_meta.append(
                {
                    "angle": angle.split("—")[0].strip(),
                    "draft": tweet_text,
                    "chars": f"{tweet_effective_length(tweet_text)}/{max_chars}",
                }
            )

        self.last_candidates = candidates_meta

        if not valid_preds:
            raise RuntimeError("Parallel angle exploration produced no valid candidates.")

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

        best_tweet = strip_leading_numbering(str(getattr(synth_pred, "improved_tweet", "")))
        if best_tweet and not has_ai_preamble(best_tweet) and tweet_effective_length(best_tweet) <= max_chars:
            return best_tweet, candidates_meta

        for pred in valid_preds:
            if tweet_effective_length(pred.improved_tweet) <= max_chars:
                return pred.improved_tweet, candidates_meta

        return valid_preds[0].improved_tweet, candidates_meta


# =============================================================================
# Single Tweet Signatures & Modules
# =============================================================================

class TweetGenerator(dspy.Signature):
    """Write or improve a single X (Twitter) post that preserves the core meaning of input_text,
    maximizes the listed evaluation categories, avoids repeating failed attempts, matches the
    user's voice, and strictly stays within 280 characters (URLs count as 23 chars).
    Output ONLY the tweet text."""

    input_text: str = dspy.InputField(desc="Original concept or draft to turn into a strong tweet")
    categories: List[str] = dspy.InputField(desc="Numbered evaluation criteria and their weights")
    current_tweet: str = dspy.InputField(desc="Current best tweet version (empty on first generation)")
    previous_evaluation: str = dspy.InputField(desc="Detailed scores and reasoning for current_tweet")
    failed_attempts: str = dspy.InputField(desc="Recent rejected attempts and why they failed; take a genuinely different angle")
    style_examples: str = dspy.InputField(desc="Optional examples of the author's real writing voice")
    improved_tweet: str = dspy.OutputField(
        desc=f"ONLY the final tweet text, strictly <= {TWEET_MAX_LENGTH} characters, no quotes or preamble"
    )


class TweetEvaluator(dspy.Signature):
    """Critically evaluate tweet_text against each numbered category. Compare fairly against
    current_best_tweet when provided, ensure semantic fidelity to original_text, penalize generic
    AI phrasing, and return one CategoryEvaluation per category in the exact same order.
    Do NOT penalize a candidate for keeping the same core message/facts as original_text or
    current_best_tweet; score it strictly on how clearly, punchily, and naturally it expresses them."""

    original_text: str = dspy.InputField(desc="Original input concept that started optimization")
    current_best_tweet: str = dspy.InputField(desc="Current best tweet for reference (empty on baseline/first evaluation)")
    tweet_text: str = dspy.InputField(desc="Candidate tweet to evaluate")
    categories: List[str] = dspy.InputField(desc="Exact numbered list of evaluation categories")
    evaluations: List[CategoryEvaluation] = dspy.OutputField(
        desc=f"Exactly one CategoryEvaluation per input category in order, with concrete reasoning and integer score ({MIN_SCORE}-{MAX_SCORE})"
    )


class TweetGeneratorModule(dspy.Module):
    """
    DSPy module for generating/improving single tweets.
    - Streams the first attempt via dspy.streamify when enabled.
    - Falls back to dspy.Refine only if hard constraints (<=280 chars, no AI preamble) are violated.
    """

    def __init__(self, refine_attempts: int = REFINE_MAX_ATTEMPTS):
        super().__init__()
        self.base_generate = dspy.ChainOfThought(TweetGenerator)
        self.refine_attempts = refine_attempts
        self.generate = dspy.Refine(
            module=self.base_generate,
            N=refine_attempts,
            reward_fn=tweet_constraints_reward,
            threshold=1.0,
        )
        self.last_usage: TokenUsage = TokenUsage()

    def rebuild_refine(self) -> None:
        """Re-wrap self.base_generate after loading a GEPA-compiled voice profile."""
        self.generate = dspy.Refine(
            module=self.base_generate,
            N=self.refine_attempts,
            reward_fn=tweet_constraints_reward,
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
                previous_evaluation=format_evaluation_for_generator(previous_evaluation),
                failed_attempts=format_failed_attempts(failed_attempts or []),
                style_examples=format_style_examples(style_examples),
            )

            # Fast path with live streaming: run base_generate first; only invoke Refine if constraints fail
            if enable_streaming and on_stream_chunk is not None:
                streamed_pred = run_with_optional_stream(
                    self.base_generate,
                    field_name="improved_tweet",
                    on_stream_chunk=on_stream_chunk,
                    enable_streaming=True,
                    **call_kwargs,
                )
                self.last_usage = self.last_usage + extract_prediction_usage(streamed_pred)
                if tweet_constraints_reward({"max_chars": TWEET_MAX_LENGTH}, streamed_pred) >= 1.0:
                    tweet = clean_tweet_text(streamed_pred.improved_tweet)
                    if tweet:
                        return tweet

            result = self.generate(**call_kwargs)
            self.last_usage = self.last_usage + extract_prediction_usage(result)
            tweet = clean_tweet_text(result.improved_tweet)
            if not tweet:
                raise ValueError("Generator returned an empty tweet")
            return tweet
        except Exception as e:
            raise RuntimeError(f"{ERROR_GENERATION}: {str(e)}") from e


class TweetEvaluatorModule(dspy.Module):
    """DSPy module for deterministic, weighted structured evaluation with strict validation."""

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
                    retry_lm = dspy.settings.lm.copy(temperature=0.2, rollout_id=attempt)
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

        raise RuntimeError(f"{ERROR_EVALUATION} after {self.max_retries + 1} attempts: {last_error}")


# =============================================================================
# Surgical Thread Signatures & Modules
# =============================================================================

class ThreadOutline(dspy.Signature):
    """Break input_text into a tightly connected X thread outline (Beat Sheet).
    Tweet 0 MUST have role='hook' (curiosity gap or clear promise).
    Middle tweets MUST have role='body' or 'transition', each covering ONE focused idea.
    The final tweet MUST have role='payoff' delivering on the hook's promise."""

    input_text: str = dspy.InputField(desc="Raw concept, notes, or article to structure into a thread")
    target_length: int = dspy.InputField(desc="Exact number of tweets in the thread")
    categories: List[str] = dspy.InputField(desc="Numbered evaluation criteria and weights")
    style_examples: str = dspy.InputField(desc="Optional examples of the author's writing voice")
    beats: List[ThreadBeat] = dspy.OutputField(
        desc="Ordered list of exactly target_length ThreadBeat objects with sequential 0-based index"
    )


class ThreadDrafter(dspy.Signature):
    """Write a complete, cohesive X thread following the provided Beat Sheet.
    Each tweet must deliver its beat's key_point and end in a way that pulls the reader
    into the next tweet. Do NOT include numbering like '1/5' inside the text.
    Every tweet MUST strictly stay within max_chars."""

    input_text: str = dspy.InputField(desc="Original source material")
    beats: List[ThreadBeat] = dspy.InputField(desc="Ordered beat sheet to follow strictly")
    max_chars: int = dspy.InputField(desc="Hard maximum effective character count per tweet")
    style_examples: str = dspy.InputField(desc="Optional examples of the author's real voice")
    tweets: List[str] = dspy.OutputField(
        desc="List of tweet strings matching beats in exact order, each <= max_chars, no numbering prefix"
    )


class SurgicalTweetRefiner(dspy.Signature):
    """Rewrite ONLY the target_tweet inside an existing X thread to address the critique,
    while preserving seamless continuity with prev_tweet and next_tweet.
    Avoid repeating failed_attempts. Output ONLY the rewritten tweet text with no numbering."""

    original_text: str = dspy.InputField(desc="Original source concept for factual fidelity")
    beat: ThreadBeat = dspy.InputField(desc="Structural role and transition goal for this specific tweet")
    prev_tweet: str = dspy.InputField(desc="Immediately preceding tweet (or start-of-thread marker)")
    target_tweet: str = dspy.InputField(desc="Current version of the tweet being improved")
    next_tweet: str = dspy.InputField(desc="Immediately following tweet (or end-of-thread marker)")
    critique: str = dspy.InputField(desc="Specific critique explaining what is weak about target_tweet")
    failed_attempts: str = dspy.InputField(desc="Previously rejected rewrites for this tweet to avoid")
    style_examples: str = dspy.InputField(desc="Optional examples of the author's writing voice")
    max_chars: int = dspy.InputField(desc="Hard maximum effective character count for this tweet")
    refined_tweet: str = dspy.OutputField(
        desc="ONLY the rewritten tweet text, strictly <= max_chars, no quotes or numbering"
    )


class ThreadEvaluator(dspy.Signature):
    """Evaluate a complete X thread across the numbered categories, checking hook strength,
    tweet-to-tweet transitions, pacing, and payoff fidelity to original_text.
    Identify the SINGLE weakest tweet (0-based weakest_tweet_index) and give an actionable
    critique so the next iteration can surgically improve only that tweet."""

    original_text: str = dspy.InputField(desc="Original source concept")
    current_best_thread: str = dspy.InputField(desc="Current best thread for reference (empty on initial eval)")
    candidate_thread: str = dspy.InputField(desc="Formatted candidate thread with [1/N] markers")
    tweet_count: int = dspy.InputField(desc="Total number of tweets in candidate_thread (valid indices: 0 to tweet_count-1)")
    categories: List[str] = dspy.InputField(desc="Exact numbered list of evaluation categories")
    evaluations: List[CategoryEvaluation] = dspy.OutputField(
        desc=f"Exactly one CategoryEvaluation per input category in order, score ({MIN_SCORE}-{MAX_SCORE})"
    )
    weakest_tweet_index: int = dspy.OutputField(
        desc="0-based index of the single weakest tweet or broken transition in the thread"
    )
    weakest_tweet_critique: str = dspy.OutputField(
        desc=(
            "Concrete, actionable instruction on how to improve that specific tweet and its transition. "
            "Never ask the writer to invent facts, numbers, or anecdotes not present in original_text; "
            "critique only wording, structure, punchiness, and transitions."
        )
    )


class ThreadOutlineModule(dspy.Module):
    """Generates a structured Beat Sheet before drafting any tweet."""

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
    ) -> List[ThreadBeat]:
        self.last_usage = TokenUsage()
        cat_configs = normalize_categories(categories)
        result = self.plan(
            input_text=input_text,
            target_length=target_length,
            categories=format_categories_for_prompt(cat_configs),
            style_examples=format_style_examples(style_examples),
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
    """Drafts the initial thread from a Beat Sheet with dspy.Refine enforcing length limits."""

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
    ) -> List[str]:
        self.last_usage = TokenUsage()
        result = self.draft(
            input_text=input_text,
            beats=beats,
            max_chars=max_chars,
            style_examples=format_style_examples(style_examples),
        )
        self.last_usage = extract_prediction_usage(result)
        cleaned = [strip_leading_numbering(str(t)) for t in (result.tweets or []) if str(t).strip()]
        if len(cleaned) < 2:
            raise RuntimeError("ThreadDrafterModule failed to generate a valid thread.")
        return cleaned


class SurgicalTweetRefinerModule(dspy.Module):
    """Rewrites a single target tweet inside its (prev, target, next) context window with optional streaming."""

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
            style_examples=format_style_examples(style_examples),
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
            raise RuntimeError("SurgicalTweetRefinerModule returned an empty tweet.")
        return refined


class ThreadEvaluatorModule(dspy.Module):
    """Evaluates a full thread and pinpoints the weakest tweet index for surgical refinement."""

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
    ) -> EvaluationResult:
        self.last_usage = TokenUsage()
        cat_configs = normalize_categories(categories)
        formatted_cats = format_categories_for_prompt(cat_configs)
        weights = [cat.weight for cat in cat_configs]
        tweet_count = len(candidate_thread)

        formatted_candidate = format_thread_for_prompt(candidate_thread)
        formatted_best = format_thread_for_prompt(current_best_thread) if current_best_thread else ""

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                if attempt > 0 and dspy.settings.lm is not None:
                    retry_lm = dspy.settings.lm.copy(temperature=0.2, rollout_id=attempt)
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
                    weakest_tweet_critique=critique or "Strengthen clarity and transition flow.",
                )
            except Exception as e:
                last_error = e

        raise RuntimeError(f"Thread evaluation failed after {self.max_retries + 1} attempts: {last_error}")
