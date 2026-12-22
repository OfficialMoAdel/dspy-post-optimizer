"""
Any-to-Any Parallel Cascade Repurposer with deterministic PostValidator hard gate
and explicit per-platform error reporting.
"""

from typing import Any, List, Optional, Sequence, Tuple, Union

import dspy

from post_optimizer.constants import DEFAULT_ARABIC_DIALECT
from post_optimizer.core.validators import PostValidator, repair_lm_context
from post_optimizer.helpers import (
    clean_tweet_text,
    extract_prediction_usage,
    format_style_examples,
    format_thread_for_prompt,
    platform_effective_length,
    strip_leading_numbering,
)
from post_optimizer.models import (
    CascadeDraft,
    GlossaryEntry,
    PersonaPreset,
    PlatformProfile,
    RegisterPack,
    TokenUsage,
    ValidationResult,
)
from post_optimizer.platforms import build_platform_context_note, get_platform_profile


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
    """Repurposes an approved Anchor post into multiple target platforms concurrently with hard validation."""

    def __init__(self, repair_attempts: int = 1):
        super().__init__()
        self.single_adapter = dspy.ChainOfThought(SinglePlatformRepurpose)
        self.multi_adapter = dspy.ChainOfThought(MultiPartPlatformRepurpose)
        self.repair_attempts = repair_attempts
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        original_concept: str,
        source_platform: PlatformProfile,
        anchor_content: Union[str, List[str]],
        target_platform_ids: List[str],
        persona: PersonaPreset,
        language: str = "auto",
        arabic_dialect: str = DEFAULT_ARABIC_DIALECT,
        style_examples: Optional[List[str]] = None,
        target_parts: int = 5,
        fact_vault_text: str = "",
        banned_phrases: Optional[Sequence[str]] = None,
        register_pack: Optional[RegisterPack] = None,
        workspace_glossary: Optional[Sequence[GlossaryEntry]] = None,
        warmth_level: Optional[str] = None,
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
        glossary_query_text = f"{original_concept}\n{anchor_str}".strip()

        exec_pairs = []
        target_profiles: List[PlatformProfile] = []
        target_examples: List[dspy.Example] = []

        for pid in target_platform_ids:
            prof = get_platform_profile(pid)
            target_profiles.append(prof)
            rules = build_platform_context_note(
                prof,
                persona,
                language=language,
                arabic_dialect=arabic_dialect,
                fact_vault_text=fact_vault_text,
                register_pack=register_pack,
                input_text=glossary_query_text,
                workspace_glossary=workspace_glossary,
                warmth_level=warmth_level,
            )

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
            target_examples.append(ex)

        parallel = dspy.Parallel(
            num_threads=min(4, len(exec_pairs)),
            max_errors=len(exec_pairs),
            return_failed_examples=True,
            provide_traceback=False,
            disable_progress_bar=True,
        )
        raw_results, _failed_examples, exceptions = parallel(exec_pairs)

        exc_iter = iter(exceptions)
        drafts: List[CascadeDraft] = []
        active_lm = dspy.settings.lm

        for prof, ex, pred in zip(target_profiles, target_examples, raw_results):
            if pred is None:
                exc = next(exc_iter, None)
                err_msg = (
                    f"Generation failed: {exc}"
                    if exc
                    else "Generation failed unexpectedly."
                )
                drafts.append(
                    CascadeDraft(
                        platform_id=prof.id,
                        platform_label=prof.name,
                        kind=prof.kind,
                        content=[] if prof.kind == "multi" else "",
                        language=language,
                        error=err_msg,
                    )
                )
                continue

            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            visual = (getattr(pred, "visual_suggestion", "") or "").strip()

            if prof.kind == "multi":
                per_item_budget = (
                    prof.max_chars - 7 if prof.id == "x_thread" else prof.max_chars
                )
                cleaned_parts = [
                    strip_leading_numbering(str(p))
                    for p in (getattr(pred, "parts", None) or [])
                    if str(p).strip()
                ]
                val = PostValidator.validate_multi(
                    cleaned_parts,
                    platform=prof,
                    expected_count=None,
                    custom_max_chars=per_item_budget,
                    banned_phrases=banned_phrases,
                    register_pack=register_pack,
                    warmth_level=warmth_level,
                    language=language,
                )
                if not val.is_valid and self.repair_attempts > 0:
                    repaired_parts, repaired_visual, repair_val = self._repair_multi(
                        ex=ex,
                        prof=prof,
                        per_item_budget=per_item_budget,
                        feedback=val.feedback_line(),
                        active_lm=active_lm,
                        banned_phrases=banned_phrases,
                        register_pack=register_pack,
                        warmth_level=warmth_level,
                        language=language,
                    )
                    if repair_val.is_valid:
                        cleaned_parts = repaired_parts
                        visual = repaired_visual or visual
                        val = repair_val

                if not val.is_valid:
                    drafts.append(
                        CascadeDraft(
                            platform_id=prof.id,
                            platform_label=prof.name,
                            kind="multi",
                            content=[],
                            visual_suggestion=visual,
                            language=language,
                            error=f"Constraint validation failed: {val.feedback_line()}",
                        )
                    )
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
                val = PostValidator.validate_single(
                    text,
                    platform=prof,
                    banned_phrases=banned_phrases,
                    register_pack=register_pack,
                    warmth_level=warmth_level,
                    language=language,
                )
                if not val.is_valid and self.repair_attempts > 0:
                    repaired_text, repaired_visual, repair_val = self._repair_single(
                        ex=ex,
                        prof=prof,
                        feedback=val.feedback_line(),
                        active_lm=active_lm,
                        banned_phrases=banned_phrases,
                        register_pack=register_pack,
                        warmth_level=warmth_level,
                        language=language,
                    )
                    if repair_val.is_valid:
                        text = repaired_text
                        visual = repaired_visual or visual
                        val = repair_val

                if not val.is_valid:
                    drafts.append(
                        CascadeDraft(
                            platform_id=prof.id,
                            platform_label=prof.name,
                            kind="single",
                            content="",
                            visual_suggestion=visual,
                            language=language,
                            error=f"Constraint validation failed: {val.feedback_line()}",
                        )
                    )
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

    def _repair_single(
        self,
        ex: dspy.Example,
        prof: PlatformProfile,
        feedback: str,
        active_lm: Any,
        banned_phrases: Optional[Sequence[str]] = None,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Tuple[str, str, ValidationResult]:
        kwargs = dict(ex.inputs())
        kwargs["platform_rules"] = (
            f"{kwargs['platform_rules']}\nCRITICAL REPAIR REQUIREMENT: {feedback}"
        )
        try:
            if active_lm is not None:
                with repair_lm_context(active_lm, 1):
                    pred = self.single_adapter(**kwargs)
            else:
                pred = self.single_adapter(**kwargs)
            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            text = clean_tweet_text(str(getattr(pred, "adapted_content", "")))
            visual = (getattr(pred, "visual_suggestion", "") or "").strip()
            return (
                text,
                visual,
                PostValidator.validate_single(
                    text,
                    platform=prof,
                    banned_phrases=banned_phrases,
                    register_pack=register_pack,
                    warmth_level=warmth_level,
                    language=language,
                ),
            )
        except Exception as e:
            return (
                "",
                "",
                ValidationResult(
                    is_valid=False,
                    max_chars=prof.max_chars,
                    errors=[f"Repair failed: {e}"],
                ),
            )

    def _repair_multi(
        self,
        ex: dspy.Example,
        prof: PlatformProfile,
        per_item_budget: int,
        feedback: str,
        active_lm: Any,
        banned_phrases: Optional[Sequence[str]] = None,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Tuple[List[str], str, ValidationResult]:
        kwargs = dict(ex.inputs())
        kwargs["platform_rules"] = (
            f"{kwargs['platform_rules']}\nCRITICAL REPAIR REQUIREMENT: {feedback}"
        )
        try:
            if active_lm is not None:
                with repair_lm_context(active_lm, 1):
                    pred = self.multi_adapter(**kwargs)
            else:
                pred = self.multi_adapter(**kwargs)
            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            parts = [
                strip_leading_numbering(str(p))
                for p in (getattr(pred, "parts", None) or [])
                if str(p).strip()
            ]
            visual = (getattr(pred, "visual_suggestion", "") or "").strip()
            return (
                parts,
                visual,
                PostValidator.validate_multi(
                    parts,
                    platform=prof,
                    expected_count=None,
                    custom_max_chars=per_item_budget,
                    banned_phrases=banned_phrases,
                    register_pack=register_pack,
                    warmth_level=warmth_level,
                    language=language,
                ),
            )
        except Exception as e:
            return (
                [],
                "",
                ValidationResult(
                    is_valid=False,
                    max_chars=per_item_budget,
                    errors=[f"Repair failed: {e}"],
                ),
            )
