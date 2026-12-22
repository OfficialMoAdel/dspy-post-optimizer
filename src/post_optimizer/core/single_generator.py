"""
Single-post DSPy signature & generator module with live streaming and deterministic repair loop.
"""

from typing import Callable, List, Optional, Sequence, Union

import dspy

from post_optimizer.constants import ERROR_GENERATION, REFINE_MAX_ATTEMPTS
from post_optimizer.core.validators import (
    PostValidator,
    repair_lm_context,
    run_with_optional_stream,
)
from post_optimizer.helpers import (
    clean_tweet_text,
    extract_prediction_usage,
    format_categories_for_prompt,
    format_evaluation_for_generator,
    format_failed_attempts,
    format_style_examples,
    normalize_categories,
)
from post_optimizer.models import (
    CategoryConfig,
    EvaluationResult,
    FailedAttempt,
    PlatformProfile,
    RegisterPack,
    TokenUsage,
    ValidationResult,
)
from post_optimizer.platforms import get_platform_profile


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


class TweetGeneratorModule(dspy.Module):
    """Platform-aware Single Post generator with live dspy.streamify and deterministic constraint repair."""

    def __init__(
        self,
        refine_attempts: int = REFINE_MAX_ATTEMPTS,
        platform: Optional[PlatformProfile] = None,
    ):
        super().__init__()
        self.platform = platform or get_platform_profile("x_single")
        self.base_generate = dspy.ChainOfThought(TweetGenerator)
        self.refine_attempts = max(1, int(refine_attempts))
        self.last_usage: TokenUsage = TokenUsage()

    def rebuild_refine(self) -> None:
        return None

    def forward(
        self,
        input_text: str,
        categories: Sequence[Union[CategoryConfig, str]],
        current_tweet: str = "",
        previous_evaluation: Optional[EvaluationResult] = None,
        failed_attempts: Optional[List[FailedAttempt]] = None,
        style_examples: Optional[List[str]] = None,
        platform_context: str = "",
        banned_phrases: Optional[Sequence[str]] = None,
        on_stream_chunk: Optional[Callable[[str], None]] = None,
        enable_streaming: bool = False,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> str:
        self.last_usage = TokenUsage()
        try:
            cat_configs = normalize_categories(categories)
            base_failures = format_failed_attempts(failed_attempts or [])
            base_kwargs = dict(
                input_text=input_text,
                categories=format_categories_for_prompt(cat_configs),
                current_tweet=current_tweet,
                previous_evaluation=format_evaluation_for_generator(
                    previous_evaluation
                ),
                failed_attempts=base_failures,
                style_examples=format_style_examples(
                    style_examples, platform_context=platform_context
                ),
            )

            active_lm = dspy.settings.lm
            best_valid_with_warning: Optional[str] = None
            last_validation: Optional[ValidationResult] = None
            repair_notes: List[str] = []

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
                        self.base_generate,
                        field_name="improved_tweet",
                        on_stream_chunk=on_stream_chunk,
                        enable_streaming=True,
                        **call_kwargs,
                    )
                elif attempt > 0 and active_lm is not None:
                    with repair_lm_context(active_lm, attempt):
                        pred = self.base_generate(**call_kwargs)
                else:
                    pred = self.base_generate(**call_kwargs)

                self.last_usage = self.last_usage + extract_prediction_usage(pred)
                post = clean_tweet_text(str(getattr(pred, "improved_tweet", "")))
                val = PostValidator.validate_single(
                    post,
                    platform=self.platform,
                    banned_phrases=banned_phrases,
                    register_pack=register_pack,
                    warmth_level=warmth_level,
                    language=language,
                )
                last_validation = val

                if val.is_valid and not val.warnings:
                    return post
                if val.is_valid and best_valid_with_warning is None:
                    best_valid_with_warning = post

                repair_notes.append(
                    f"- Repair Attempt #{attempt + 1} failed constraint: {val.feedback_line()}"
                )

            if best_valid_with_warning is not None:
                return best_valid_with_warning

            reason = (
                last_validation.feedback_line()
                if last_validation is not None
                else "Generator returned empty content"
            )
            raise ValueError(f"Generated post failed platform constraints: {reason}")
        except Exception as e:
            raise RuntimeError(f"{ERROR_GENERATION}: {str(e)}") from e
