"""
Shared single-post and multi-part repair helpers for DSPy draft modules
(`CascadeRepurposerModule` and `MultiAngleCampaignGeneratorModule`).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import dspy

from post_optimizer.core.validators import PostValidator, repair_lm_context
from post_optimizer.helpers import (
    clean_tweet_text,
    collect_lm_history_usage,
    extract_prediction_usage,
    snapshot_lm_history,
    strip_leading_numbering,
)
from post_optimizer.models import (
    PlatformProfile,
    RegisterPack,
    TokenUsage,
    ValidationResult,
)


def _collect_repair_usage(
    snap: Optional[Dict[int, int]],
    active_lm: Any,
    extracted_usage: TokenUsage,
) -> TokenUsage:
    """Prefer isolated LM history accounting (cost + cached calls) with prediction fallback."""
    if snap is not None and active_lm is not None:
        return collect_lm_history_usage(
            snap, active_lm, fallback_usage=extracted_usage
        )
    return extracted_usage


def _invoke_repair(
    *,
    predictor: Any,
    ex: dspy.Example,
    context_key: str,
    feedback: str,
    active_lm: Any,
) -> Tuple[Any, TokenUsage]:
    """Execute one repair prediction call and immediately extract its token usage."""
    kwargs = dict(ex.inputs())
    kwargs[context_key] = (
        f"{kwargs[context_key]}\nCRITICAL REPAIR REQUIREMENT: {feedback}"
    )
    if active_lm is not None:
        with repair_lm_context(active_lm, 1):
            pred = predictor(**kwargs)
    else:
        pred = predictor(**kwargs)
    return pred, extract_prediction_usage(pred)


def repair_single_draft(
    *,
    predictor: Any,
    ex: dspy.Example,
    prof: PlatformProfile,
    context_key: str,
    output_field: str,
    feedback: str,
    active_lm: Any,
    custom_max_chars: Optional[int] = None,
    banned_phrases: Optional[Sequence[str]] = None,
    register_pack: Optional[RegisterPack] = None,
    warmth_level: Optional[str] = None,
    language: Optional[str] = None,
) -> Tuple[str, str, ValidationResult, TokenUsage]:
    """Run one targeted single-post repair call and validate deterministically."""
    fallback_max_chars = (
        custom_max_chars if custom_max_chars is not None else prof.max_chars
    )
    usage_delta = TokenUsage()
    snap = snapshot_lm_history(active_lm) if active_lm is not None else None
    try:
        pred, usage_delta = _invoke_repair(
            predictor=predictor,
            ex=ex,
            context_key=context_key,
            feedback=feedback,
            active_lm=active_lm,
        )
        text = clean_tweet_text(str(getattr(pred, output_field, "")))
        visual = str(getattr(pred, "visual_suggestion", "") or "").strip()
        validation = PostValidator.validate_single(
            text,
            platform=prof,
            custom_max_chars=custom_max_chars,
            banned_phrases=banned_phrases,
            register_pack=register_pack,
            warmth_level=warmth_level,
            language=language,
        )
        return (
            text,
            visual,
            validation,
            _collect_repair_usage(snap, active_lm, usage_delta),
        )
    except Exception as exc:
        usage_delta = _collect_repair_usage(snap, active_lm, usage_delta)
        return (
            "",
            "",
            ValidationResult(
                is_valid=False,
                max_chars=fallback_max_chars,
                errors=[f"Repair failed: {exc}"],
            ),
            usage_delta,
        )


def repair_multi_draft(
    *,
    predictor: Any,
    ex: dspy.Example,
    prof: PlatformProfile,
    context_key: str,
    per_item_budget: int,
    feedback: str,
    active_lm: Any,
    banned_phrases: Optional[Sequence[str]] = None,
    register_pack: Optional[RegisterPack] = None,
    warmth_level: Optional[str] = None,
    language: Optional[str] = None,
) -> Tuple[List[str], str, ValidationResult, TokenUsage]:
    """Run one targeted multi-part repair call and validate deterministically."""
    usage_delta = TokenUsage()
    snap = snapshot_lm_history(active_lm) if active_lm is not None else None
    try:
        pred, usage_delta = _invoke_repair(
            predictor=predictor,
            ex=ex,
            context_key=context_key,
            feedback=feedback,
            active_lm=active_lm,
        )
        parts = [
            strip_leading_numbering(str(p))
            for p in (getattr(pred, "parts", None) or [])
            if str(p).strip()
        ]
        visual = str(getattr(pred, "visual_suggestion", "") or "").strip()
        validation = PostValidator.validate_multi(
            parts,
            platform=prof,
            expected_count=None,
            custom_max_chars=per_item_budget,
            banned_phrases=banned_phrases,
            register_pack=register_pack,
            warmth_level=warmth_level,
            language=language,
        )
        return (
            parts,
            visual,
            validation,
            _collect_repair_usage(snap, active_lm, usage_delta),
        )
    except Exception as exc:
        usage_delta = _collect_repair_usage(snap, active_lm, usage_delta)
        return (
            [],
            "",
            ValidationResult(
                is_valid=False,
                max_chars=per_item_budget,
                errors=[f"Repair failed: {exc}"],
            ),
            usage_delta,
        )
