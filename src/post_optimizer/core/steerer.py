"""
One-Click Surgical Post Steerer with deterministic Python-enforced `locked_prefix` (Lock Hook)
and PostValidator hard gate (v9).
"""

from typing import List, Optional, Sequence

import dspy

from post_optimizer.core.validators import PostValidator, repair_lm_context
from post_optimizer.helpers import (
    clean_tweet_text,
    extract_prediction_usage,
    format_style_examples,
)
from post_optimizer.models import (
    PlatformProfile,
    RegisterPack,
    SteerResult,
    TokenUsage,
    ValidationResult,
)
from post_optimizer.platforms import get_platform_profile


def extract_first_line_hook(post_text: str) -> str:
    """Extract the non-empty opening first line to lock verbatim during Lock Hook steering."""
    for line in (post_text or "").splitlines():
        if line.strip():
            return line.strip()
    return (post_text or "").strip()


def enforce_locked_prefix(output_text: str, locked_prefix: str) -> str:
    """
    Deterministically enforce that `output_text` starts verbatim with `locked_prefix`.
    Even if the LLM slightly alters punctuation/wording on line 1 or omits the hook,
    Python restores the exact locked opening line and stitches the rewritten body cleanly.
    """
    prefix = (locked_prefix or "").strip()
    if not prefix:
        return output_text

    cleaned = clean_tweet_text(output_text)
    if not cleaned:
        return prefix

    # Already starts verbatim with locked_prefix -> preserve exact suffix cleanly without leading spaces
    if cleaned.startswith(prefix):
        rest = cleaned[len(prefix) :].strip()
        return f"{prefix}\n\n{rest}".strip() if rest else prefix

    # Split rewritten output into lines; drop any rewritten line 1 that attempted to mimic/replace the hook
    lines = cleaned.splitlines()
    body_lines = lines[1:] if len(lines) > 1 else lines
    body = "\n".join(body_lines).strip()
    if not body:
        return prefix
    if body.startswith(prefix):
        body = body[len(prefix) :].strip()
    return f"{prefix}\n\n{body}".strip() if body else prefix


class SurgicalPostSteerer(dspy.Signature):
    """Apply the single surgical steering_instruction to current_post while preserving all real
    facts from original_concept (never invent facts). Obey all platform rules, max_chars, persona,
    and language/dialect directives in platform_context. If locked_prefix is non-empty, you MUST
    keep locked_prefix verbatim as line 1 and rewrite ONLY the body below it. Output ONLY the
    final post text with zero preamble or quotes."""

    original_concept: str = dspy.InputField(
        desc="Original raw idea for factual grounding"
    )
    current_post: str = dspy.InputField(desc="Current winning post to steer")
    steering_instruction: str = dspy.InputField(
        desc="Exact surgical edit instruction to apply"
    )
    locked_prefix: str = dspy.InputField(
        desc="Exact opening line that MUST stay verbatim (empty string if unlocked)"
    )
    platform_context: str = dspy.InputField(
        desc="Target platform rules, max_chars, fold limit, persona, and language/dialect"
    )
    style_examples: str = dspy.InputField(
        desc="Optional examples of the author's real voice"
    )
    max_chars: int = dspy.InputField(desc="Hard maximum effective character count")
    steered_post: str = dspy.OutputField(
        desc="ONLY the steered post text, strictly <= max_chars, no quotes or preamble"
    )


class SurgicalPostSteererModule(dspy.Module):
    """Fast 1-pass surgical steering module with deterministic Lock Hook and PostValidator gate."""

    def __init__(
        self,
        platform: Optional[PlatformProfile] = None,
        repair_attempts: int = 2,
    ):
        super().__init__()
        self.platform = platform or get_platform_profile("x_single")
        self.steer = dspy.ChainOfThought(SurgicalPostSteerer)
        self.repair_attempts = max(1, int(repair_attempts))
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        original_concept: str,
        current_post: str,
        steering_instruction: str,
        platform_context: str = "",
        style_examples: Optional[List[str]] = None,
        locked_prefix: str = "",
        banned_phrases: Optional[Sequence[str]] = None,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> SteerResult:
        self.last_usage = TokenUsage()
        prefix = (locked_prefix or "").strip()
        style_text = format_style_examples(style_examples)
        active_lm = dspy.settings.lm
        repair_notes: List[str] = []
        last_val: Optional[ValidationResult] = None

        for attempt in range(self.repair_attempts):
            instruction_payload = (
                f"{steering_instruction}\nCRITICAL REPAIR REQUIREMENT: "
                + " | ".join(repair_notes)
                if repair_notes
                else steering_instruction
            )
            call_kwargs = dict(
                original_concept=original_concept,
                current_post=current_post,
                steering_instruction=instruction_payload,
                locked_prefix=prefix,
                platform_context=platform_context
                or f"Target Platform: {self.platform.name} (max {self.platform.max_chars} chars).",
                style_examples=style_text,
                max_chars=self.platform.max_chars,
            )
            if attempt > 0 and active_lm is not None:
                with repair_lm_context(active_lm, attempt):
                    pred = self.steer(**call_kwargs)
            else:
                pred = self.steer(**call_kwargs)

            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            raw_text = clean_tweet_text(str(getattr(pred, "steered_post", "")))
            candidate = enforce_locked_prefix(raw_text, prefix) if prefix else raw_text

            val = PostValidator.validate_single(
                candidate,
                platform=self.platform,
                banned_phrases=banned_phrases,
                register_pack=register_pack,
                warmth_level=warmth_level,
                language=language,
            )
            last_val = val
            if val.is_valid:
                return SteerResult(
                    content=candidate,
                    instruction_applied=steering_instruction,
                    locked_prefix=prefix,
                    usage=self.last_usage,
                )
            repair_notes.append(val.feedback_line())

        reason = last_val.feedback_line() if last_val else "Empty steered output"
        raise RuntimeError(f"Steering failed platform constraints: {reason}")
