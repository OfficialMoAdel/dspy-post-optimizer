"""
Multi-part (X Thread & Instagram Carousel) DSPy signatures and modules:
- ThreadOutlineModule (Beat Sheet planning)
- ThreadDrafterModule (constraint-validated drafting)
- SurgicalTweetRefinerModule (single-slot refinement with live streaming + repair)
"""

from typing import Callable, List, Optional, Sequence, Union

import dspy

from post_optimizer.constants import REFINE_MAX_ATTEMPTS, TWEET_MAX_LENGTH
from post_optimizer.core.validators import (
    PostValidator,
    repair_lm_context,
    run_with_optional_stream,
)
from post_optimizer.helpers import (
    extract_prediction_usage,
    format_categories_for_prompt,
    format_failed_attempts,
    format_style_examples,
    normalize_categories,
    strip_leading_numbering,
)
from post_optimizer.models import (
    CategoryConfig,
    FailedAttempt,
    PlatformProfile,
    RegisterPack,
    ThreadBeat,
    TokenUsage,
    ValidationResult,
)
from post_optimizer.platforms import get_platform_profile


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
    """Multi-part drafter with deterministic constraint validation and temp-preserving repair."""

    def __init__(
        self,
        refine_attempts: int = REFINE_MAX_ATTEMPTS,
        platform: Optional[PlatformProfile] = None,
    ):
        super().__init__()
        self.platform = platform or get_platform_profile("x_thread")
        self.base_draft = dspy.ChainOfThought(ThreadDrafter)
        self.refine_attempts = max(1, int(refine_attempts))
        self.last_usage: TokenUsage = TokenUsage()

    def rebuild_refine(self) -> None:
        return None

    def forward(
        self,
        input_text: str,
        beats: List[ThreadBeat],
        max_chars: int = TWEET_MAX_LENGTH,
        style_examples: Optional[List[str]] = None,
        platform_context: str = "",
        banned_phrases: Optional[Sequence[str]] = None,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> List[str]:
        self.last_usage = TokenUsage()
        base_style = format_style_examples(
            style_examples, platform_context=platform_context
        )
        active_lm = dspy.settings.lm
        repair_notes: List[str] = []
        last_val: Optional[ValidationResult] = None
        cleaned: List[str] = []

        for attempt in range(self.refine_attempts):
            style_payload = (
                f"{base_style}\n\nCRITICAL REPAIR REQUIREMENTS:\n"
                + "\n".join(repair_notes)
                if repair_notes
                else base_style
            )
            call_kwargs = dict(
                input_text=input_text,
                beats=beats,
                max_chars=max_chars,
                style_examples=style_payload,
            )
            if attempt > 0 and active_lm is not None:
                with repair_lm_context(active_lm, attempt):
                    result = self.base_draft(**call_kwargs)
            else:
                result = self.base_draft(**call_kwargs)

            self.last_usage = self.last_usage + extract_prediction_usage(result)
            cleaned = [
                strip_leading_numbering(str(t))
                for t in (result.tweets or [])
                if str(t).strip()
            ]
            val = PostValidator.validate_multi(
                cleaned,
                platform=self.platform,
                expected_count=len(beats),
                custom_max_chars=max_chars,
                banned_phrases=banned_phrases,
                register_pack=register_pack,
                warmth_level=warmth_level,
                language=language,
            )
            last_val = val
            if val.is_valid:
                return cleaned
            repair_notes.append(f"- Attempt #{attempt + 1}: {val.feedback_line()}")

        if (
            last_val is not None
            and len(cleaned) >= 2
            and PostValidator.validate_multi(
                cleaned,
                platform=self.platform,
                expected_count=None,
                custom_max_chars=max_chars,
                banned_phrases=banned_phrases,
                register_pack=register_pack,
                warmth_level=warmth_level,
                language=language,
            ).is_valid
        ):
            return cleaned

        reason = last_val.feedback_line() if last_val else "Unknown drafting failure"
        raise RuntimeError(
            f"ThreadDrafterModule failed platform constraints: {reason}"
        )


class SurgicalTweetRefinerModule(dspy.Module):
    """Single-slot refiner with live streaming and deterministic temp-preserving repair."""

    def __init__(
        self,
        refine_attempts: int = REFINE_MAX_ATTEMPTS,
        platform: Optional[PlatformProfile] = None,
    ):
        super().__init__()
        self.platform = platform or get_platform_profile("x_thread")
        self.base_refine = dspy.ChainOfThought(SurgicalTweetRefiner)
        self.refine_attempts = max(1, int(refine_attempts))
        self.last_usage: TokenUsage = TokenUsage()

    def rebuild_refine(self) -> None:
        return None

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
        banned_phrases: Optional[Sequence[str]] = None,
        on_stream_chunk: Optional[Callable[[str], None]] = None,
        enable_streaming: bool = False,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> str:
        self.last_usage = TokenUsage()
        base_failures = format_failed_attempts(failed_attempts or [])
        base_kwargs = dict(
            original_text=original_text,
            beat=beat,
            prev_tweet=prev_tweet,
            target_tweet=target_tweet,
            next_tweet=next_tweet,
            critique=critique,
            failed_attempts=base_failures,
            style_examples=format_style_examples(
                style_examples, platform_context=platform_context
            ),
            max_chars=max_chars,
        )

        active_lm = dspy.settings.lm
        repair_notes: List[str] = []
        last_val: Optional[ValidationResult] = None

        for attempt in range(self.refine_attempts):
            call_kwargs = dict(base_kwargs)
            if repair_notes:
                call_kwargs["failed_attempts"] = (
                    f"{base_failures}\n" + "\n".join(repair_notes)
                    if base_failures != "None yet."
                    else "\n".join(repair_notes)
                )

            if attempt == 0 and enable_streaming and on_stream_chunk is not None:
                pred = run_with_optional_stream(
                    self.base_refine,
                    field_name="refined_tweet",
                    on_stream_chunk=on_stream_chunk,
                    enable_streaming=True,
                    **call_kwargs,
                )
            elif attempt > 0 and active_lm is not None:
                with repair_lm_context(active_lm, attempt):
                    pred = self.base_refine(**call_kwargs)
            else:
                pred = self.base_refine(**call_kwargs)

            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            refined = strip_leading_numbering(str(getattr(pred, "refined_tweet", "")))
            val = PostValidator.validate_single(
                refined,
                platform=self.platform,
                custom_max_chars=max_chars,
                strip_numbering=True,
                banned_phrases=banned_phrases,
                register_pack=register_pack,
                enable_ngram_override=False,
                warmth_level=warmth_level,
                language=language,
            )
            last_val = val
            if val.is_valid:
                return refined
            repair_notes.append(
                f"- Repair Attempt #{attempt + 1} failed constraint: {val.feedback_line()}"
            )

        reason = last_val.feedback_line() if last_val else "Empty refinement output"
        raise RuntimeError(
            f"SurgicalTweetRefinerModule failed platform constraints: {reason}"
        )
