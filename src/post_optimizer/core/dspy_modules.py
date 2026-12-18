"""
DSPy 3.5 signatures and modules for Multi-Platform Social Content Optimizer:
- Deterministic PostValidator hard gate (max_chars, t.co URLs, emoji weight, AI preambles, fold)
- Platform-aware Single Post generation (deterministic repair loop + live dspy.streamify) & evaluation
- Platform-aware Multi-Part (X Thread / Instagram Carousel) planning, drafting, surgical refinement & evaluation
- Parallel Multi-Angle Explorer (dspy.Parallel + full-text AngleSynthesis preserving all paragraphs & context)
- Smart Content Router (normalized platform ID matching)
- Parallel Cascade Repurposer (validated per-platform adaptation with explicit partial error reporting)
"""

import re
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
    ValidationResult,
)
from post_optimizer.platforms import (
    build_platform_context_note,
    get_platform_profile,
)

# =============================================================================
# Deterministic PostValidator Hard Gate
# =============================================================================


class PostValidator:
    """Deterministic platform constraint gate enforced before scoring or accepting outputs."""

    @staticmethod
    def validate_single(
        text: str,
        platform: PlatformProfile,
        custom_max_chars: Optional[int] = None,
        strip_numbering: bool = False,
    ) -> ValidationResult:
        max_chars = custom_max_chars if custom_max_chars is not None else platform.max_chars
        cleaned = (
            strip_leading_numbering(str(text or ""))
            if strip_numbering
            else clean_tweet_text(str(text or ""))
        )
        errors: List[str] = []
        warnings: List[str] = []

        if not cleaned:
            errors.append("Output is empty; emit ONLY the final post text.")
            return ValidationResult(
                is_valid=False,
                effective_length=0,
                max_chars=max_chars,
                errors=errors,
            )

        if has_ai_preamble(cleaned):
            errors.append(
                "Contains AI preamble phrase; emit ONLY the post text with no intro label."
            )

        eff_len = tweet_effective_length(
            cleaned, counts_urls_as_23=platform.counts_urls_as_23
        )
        if eff_len > max_chars:
            overflow = eff_len - max_chars
            errors.append(
                f"Exceeds character limit ({eff_len}/{max_chars} chars); cut at least {overflow} chars without dropping facts."
            )

        # Unified exact 1.0x Above-the-Fold check (matches UI badge)
        if platform.hook_fold_chars is not None and platform.kind == "single":
            first_line_len = len(cleaned.split("\n", 1)[0].strip())
            if first_line_len > platform.hook_fold_chars:
                warnings.append(
                    f"Opening line exceeds fold limit ({first_line_len}/{platform.hook_fold_chars} chars before '...see more')."
                )

        return ValidationResult(
            is_valid=len(errors) == 0,
            effective_length=eff_len,
            max_chars=max_chars,
            errors=errors,
            warnings=warnings,
        )

    @staticmethod
    def validate_multi(
        parts: Sequence[str],
        platform: PlatformProfile,
        expected_count: Optional[int] = None,
        custom_max_chars: Optional[int] = None,
    ) -> ValidationResult:
        max_chars = custom_max_chars if custom_max_chars is not None else platform.max_chars
        errors: List[str] = []
        warnings: List[str] = []

        cleaned_parts = [
            strip_leading_numbering(str(p)) for p in (parts or []) if str(p).strip()
        ]
        if len(cleaned_parts) < 2:
            errors.append(
                f"Expected a multi-part {platform.item_label.lower()} sequence (at least 2 parts), got {len(cleaned_parts)}."
            )
            return ValidationResult(
                is_valid=False,
                effective_length=0,
                max_chars=max_chars,
                errors=errors,
            )

        if expected_count is not None and len(cleaned_parts) != expected_count:
            errors.append(
                f"Expected exactly {expected_count} {platform.item_label.lower()}s, got {len(cleaned_parts)}."
            )

        max_seen = 0
        for idx, part in enumerate(cleaned_parts):
            res = PostValidator.validate_single(
                part,
                platform=platform,
                custom_max_chars=max_chars,
                strip_numbering=True,
            )
            max_seen = max(max_seen, res.effective_length)
            for err in res.errors:
                errors.append(f"{platform.item_label} #{idx + 1}: {err}")

        return ValidationResult(
            is_valid=len(errors) == 0,
            effective_length=max_seen,
            max_chars=max_chars,
            errors=errors,
            warnings=warnings,
        )


def make_single_post_reward(
    max_chars: int = TWEET_MAX_LENGTH,
    counts_urls_as_23: bool = True,
    hook_fold_chars: Optional[int] = None,
) -> Callable[[dict, dspy.Prediction], float]:
    """Unified platform-aware reward function (used by GEPA feedback metric)."""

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
        if hook_fold_chars is not None:
            first_para = text.split("\n", 1)[0].strip()
            if len(first_para) > hook_fold_chars:
                return 0.75
        return 1.0

    return _reward


# =============================================================================
# Internal Helpers (LM Temp-Preserving Copy, Category Alignment, ID Normalization)
# =============================================================================


def _copy_lm_preserving_temp(lm: Any, rollout_offset: int) -> Any:
    """Copy an LM with a non-overlapping rollout_id while preserving caller temperature."""
    kwargs = getattr(lm, "kwargs", {}) or {}
    base_temp = kwargs.get("temperature")
    base_rollout = kwargs.get("rollout_id")
    try:
        next_rollout = int(base_rollout or 0) + int(rollout_offset)
    except (TypeError, ValueError):
        next_rollout = int(rollout_offset)

    copy_kwargs: Dict[str, Any] = {"rollout_id": next_rollout}
    if base_temp is not None:
        copy_kwargs["temperature"] = base_temp
    return lm.copy(**copy_kwargs)


def _normalize_cat_key(name: str) -> str:
    """Normalize category name for name-first alignment."""
    s = (name or "").strip().lower()
    s = re.sub(r"^\d+[.)]\s*", "", s)
    s = re.sub(r"\s*\(weight\s+[\d.]+\).*$", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _align_category_evaluations(
    cat_configs: List[CategoryConfig],
    raw_evals: Sequence[CategoryEvaluation],
) -> List[CategoryEvaluation]:
    """Match returned evaluations by normalized category name first, falling back to position."""
    if not raw_evals or len(raw_evals) != len(cat_configs):
        raise ValueError(
            f"Expected {len(cat_configs)} category evaluations, got {len(raw_evals) if raw_evals else 0}"
        )

    unused_indices = list(range(len(raw_evals)))
    matched: List[Optional[CategoryEvaluation]] = [None] * len(cat_configs)

    # Pass 1: exact normalized name match
    for cfg_idx, cat in enumerate(cat_configs):
        target_key = _normalize_cat_key(cat.name)
        for raw_idx in list(unused_indices):
            ev_key = _normalize_cat_key(getattr(raw_evals[raw_idx], "category", ""))
            if ev_key and ev_key == target_key:
                matched[cfg_idx] = raw_evals[raw_idx]
                unused_indices.remove(raw_idx)
                break

    # Pass 2: prefix / substring match for slightly truncated names
    for cfg_idx, cat in enumerate(cat_configs):
        if matched[cfg_idx] is not None:
            continue
        target_key = _normalize_cat_key(cat.name)
        for raw_idx in list(unused_indices):
            ev_key = _normalize_cat_key(getattr(raw_evals[raw_idx], "category", ""))
            if ev_key and (ev_key in target_key or target_key in ev_key):
                matched[cfg_idx] = raw_evals[raw_idx]
                unused_indices.remove(raw_idx)
                break

    # Pass 3: positional fallback for any remaining unmatched categories
    for cfg_idx in range(len(cat_configs)):
        if matched[cfg_idx] is None and unused_indices:
            raw_idx = unused_indices.pop(0)
            matched[cfg_idx] = raw_evals[raw_idx]

    validated: List[CategoryEvaluation] = []
    for cat, ev in zip(cat_configs, matched):
        assert ev is not None
        score = max(MIN_SCORE, min(MAX_SCORE, int(ev.score)))
        reasoning = (ev.reasoning or "").strip() or "No reasoning provided."
        validated.append(
            CategoryEvaluation(
                category=cat.name,
                reasoning=reasoning,
                score=score,
            )
        )
    return validated


def _normalize_platform_id(
    raw_value: Any,
    active_platform_ids: Sequence[str],
) -> Optional[str]:
    """Extract a valid platform_id from noisy LLM strings like '`linkedin_post`: LinkedIn'."""
    text = str(raw_value or "").strip().strip("`\"'").lower()
    if not text:
        return None
    alias_map = {"single": "x_single", "thread": "x_thread"}
    candidates = [text]
    for sep in (":", "—", "-", "(", " "):
        if sep in text:
            candidates.append(text.split(sep, 1)[0].strip().strip("`\"'"))
    for cand in candidates:
        resolved = alias_map.get(cand, cand)
        if resolved in active_platform_ids:
            return resolved
    # Substring check as last resort
    for pid in active_platform_ids:
        if pid in text:
            return pid
    return None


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

        anchor = (
            _normalize_platform_id(
                getattr(res, "recommended_anchor", ""), active_platform_ids
            )
            or active_platform_ids[0]
        )

        raw_cascade = getattr(res, "recommended_cascade", []) or []
        if isinstance(raw_cascade, str):
            raw_cascade = [part.strip() for part in raw_cascade.split(",")]

        cascade: List[str] = []
        for raw_item in raw_cascade:
            pid = _normalize_platform_id(raw_item, active_platform_ids)
            if pid and pid != anchor and pid not in cascade:
                cascade.append(pid)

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
        target_examples: List[dspy.Example] = []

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
            target_examples.append(ex)

        parallel = dspy.Parallel(
            num_threads=min(4, len(exec_pairs)),
            max_errors=len(exec_pairs),
            return_failed_examples=True,
            provide_traceback=False,
        )
        raw_results, _failed_examples, exceptions = parallel(exec_pairs)

        exc_iter = iter(exceptions)
        drafts: List[CascadeDraft] = []
        active_lm = dspy.settings.lm

        for prof, ex, pred in zip(target_profiles, target_examples, raw_results):
            if pred is None:
                exc = next(exc_iter, None)
                err_msg = (
                    f"Generation failed: {exc}" if exc else "Generation failed unexpectedly."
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
                )
                if not val.is_valid and self.repair_attempts > 0:
                    repaired_parts, repaired_visual, repair_val = self._repair_multi(
                        ex=ex,
                        prof=prof,
                        per_item_budget=per_item_budget,
                        feedback=val.feedback_line(),
                        active_lm=active_lm,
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
                val = PostValidator.validate_single(text, platform=prof)
                if not val.is_valid and self.repair_attempts > 0:
                    repaired_text, repaired_visual, repair_val = self._repair_single(
                        ex=ex,
                        prof=prof,
                        feedback=val.feedback_line(),
                        active_lm=active_lm,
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
    ) -> Tuple[str, str, ValidationResult]:
        kwargs = dict(ex.inputs())
        kwargs["platform_rules"] = (
            f"{kwargs['platform_rules']}\nCRITICAL REPAIR REQUIREMENT: {feedback}"
        )
        try:
            if active_lm is not None:
                repair_lm = _copy_lm_preserving_temp(active_lm, 1)
                with dspy.context(lm=repair_lm):
                    pred = self.single_adapter(**kwargs)
            else:
                pred = self.single_adapter(**kwargs)
            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            text = clean_tweet_text(str(getattr(pred, "adapted_content", "")))
            visual = (getattr(pred, "visual_suggestion", "") or "").strip()
            return text, visual, PostValidator.validate_single(text, platform=prof)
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
    ) -> Tuple[List[str], str, ValidationResult]:
        kwargs = dict(ex.inputs())
        kwargs["platform_rules"] = (
            f"{kwargs['platform_rules']}\nCRITICAL REPAIR REQUIREMENT: {feedback}"
        )
        try:
            if active_lm is not None:
                repair_lm = _copy_lm_preserving_temp(active_lm, 1)
                with dspy.context(lm=repair_lm):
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


# =============================================================================
# Parallel Multi-Angle Explorer (dspy.Parallel + Full-Text AngleSynthesis)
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


class ParallelAngleExplorerModule(dspy.Module):
    """Runs 3 creative angles concurrently via dspy.Parallel, then synthesizes full multi-line drafts."""

    def __init__(self, angles: Optional[List[str]] = None):
        super().__init__()
        self.angles = angles or list(HOOK_ANGLES)
        self.angle_drafter = dspy.ChainOfThought(AngleTweetDraft)
        self.synthesizer = dspy.ChainOfThought(AngleSynthesis)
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
        platform: Optional[PlatformProfile] = None,
        strip_numbering: bool = False,
    ) -> Tuple[str, List[Dict[str, str]]]:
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
        )
        raw_results = parallel(exec_pairs)

        valid_drafts: List[Tuple[str, str]] = []
        fallback_non_empty: List[Tuple[str, str]] = []
        candidates_meta: List[Dict[str, str]] = []

        for angle, pred in zip(self.angles, raw_results):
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
            )
            candidates_meta.append(
                {
                    "angle": angle_label,
                    "draft": post_text,
                    "chars": f"{val.effective_length}/{max_chars}",
                }
            )
            if val.is_valid:
                valid_drafts.append((angle_label, post_text))
            elif not has_ai_preamble(post_text):
                fallback_non_empty.append((angle_label, post_text))

        self.last_candidates = candidates_meta

        pool = valid_drafts or fallback_non_empty
        if not pool:
            raise RuntimeError(
                "Parallel angle exploration produced no valid candidates."
            )

        if len(valid_drafts) == 1 and not fallback_non_empty:
            return valid_drafts[0][1], candidates_meta

        # Pass FULL multi-line drafts into AngleSynthesis (never truncating to line 1)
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
        )
        if best_val.is_valid:
            return best_post, candidates_meta

        # Deterministic hard-gate fallback to first strictly valid angle candidate
        if valid_drafts:
            return valid_drafts[0][1], candidates_meta

        raise RuntimeError(
            f"All parallel angle candidates violated platform constraints: {best_val.feedback_line()}"
        )


# =============================================================================
# Single Post Signatures & Modules (100% compatible with GEPA JSON profiles)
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
    """Critically evaluate tweet_text against each numbered category for the target platform
    described in platform_context. Compare fairly against current_best_tweet when provided,
    ensure semantic fidelity to original_text, enforce language and persona compliance,
    penalize generic AI phrasing, and return one CategoryEvaluation per category in order.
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
    platform_context: str = dspy.InputField(
        desc="Target platform rules, char/fold limits, persona, and required output language"
    )
    evaluations: List[CategoryEvaluation] = dspy.OutputField(
        desc=f"Exactly one CategoryEvaluation per input category in order, with concrete reasoning and integer score ({MIN_SCORE}-{MAX_SCORE})"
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
        """Retained as a no-op for backwards compatibility with GEPA profile loaders."""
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
        on_stream_chunk: Optional[Callable[[str], None]] = None,
        enable_streaming: bool = False,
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
                    repair_lm = _copy_lm_preserving_temp(active_lm, attempt)
                    with dspy.context(lm=repair_lm):
                        pred = self.base_generate(**call_kwargs)
                else:
                    pred = self.base_generate(**call_kwargs)

                self.last_usage = self.last_usage + extract_prediction_usage(pred)
                post = clean_tweet_text(str(getattr(pred, "improved_tweet", "")))
                val = PostValidator.validate_single(post, platform=self.platform)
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


class TweetEvaluatorModule(dspy.Module):
    """Deterministic, platform-aware weighted structured evaluation with name-first alignment."""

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
        platform_context: str = "",
    ) -> EvaluationResult:
        self.last_usage = TokenUsage()
        cat_configs = normalize_categories(categories)
        formatted_cats = format_categories_for_prompt(cat_configs)
        weights = [cat.weight for cat in cat_configs]
        effective_ctx = (
            platform_context.strip()
            or "Evaluate clarity, authenticity, and value for the target social post."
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
                            current_best_tweet=current_best_tweet,
                            tweet_text=tweet_text,
                            categories=formatted_cats,
                            platform_context=effective_ctx,
                        )
                else:
                    result = self.evaluate(
                        original_text=original_text,
                        current_best_tweet=current_best_tweet,
                        tweet_text=tweet_text,
                        categories=formatted_cats,
                        platform_context=effective_ctx,
                    )

                self.last_usage = self.last_usage + extract_prediction_usage(result)
                validated = _align_category_evaluations(cat_configs, result.evaluations)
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
    categories for the target platform described in platform_context, checking hook strength,
    part-to-part transitions, pacing, persona/language fidelity, and payoff.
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
    platform_context: str = dspy.InputField(
        desc="Target platform rules, char limits, persona, and required output language"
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
    ) -> List[str]:
        self.last_usage = TokenUsage()
        base_style = format_style_examples(
            style_examples, platform_context=platform_context
        )
        active_lm = dspy.settings.lm
        repair_notes: List[str] = []
        last_val: Optional[ValidationResult] = None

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
                repair_lm = _copy_lm_preserving_temp(active_lm, attempt)
                with dspy.context(lm=repair_lm):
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
            )
            last_val = val
            if val.is_valid:
                return cleaned
            repair_notes.append(f"- Attempt #{attempt + 1}: {val.feedback_line()}")

        # If exact count mismatched but every part itself is valid and >= 2 parts, check relaxed count
        if (
            last_val is not None
            and len(cleaned) >= 2
            and PostValidator.validate_multi(
                cleaned,
                platform=self.platform,
                expected_count=None,
                custom_max_chars=max_chars,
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
        on_stream_chunk: Optional[Callable[[str], None]] = None,
        enable_streaming: bool = False,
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
                repair_lm = _copy_lm_preserving_temp(active_lm, attempt)
                with dspy.context(lm=repair_lm):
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


class ThreadEvaluatorModule(dspy.Module):
    """Platform-aware multi-part evaluator with name-first category alignment."""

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
        platform_context: str = "",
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
        effective_ctx = (
            platform_context.strip()
            or "Evaluate hook strength, transitions, pacing, and payoff for this multi-part post."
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
                            platform_context=effective_ctx,
                        )
                else:
                    result = self.evaluate(
                        original_text=original_text,
                        current_best_thread=formatted_best,
                        candidate_thread=formatted_candidate,
                        tweet_count=tweet_count,
                        categories=formatted_cats,
                        platform_context=effective_ctx,
                    )

                self.last_usage = self.last_usage + extract_prediction_usage(result)
                validated = _align_category_evaluations(cat_configs, result.evaluations)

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
