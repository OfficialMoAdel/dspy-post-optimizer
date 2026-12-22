"""
Deterministic PostValidator hard gate, temp-preserving LM copy helper,
and double-billing-safe streaming helper (dspy.streamify).
"""

from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import dspy

from post_optimizer.constants import TWEET_MAX_LENGTH
from post_optimizer.core.drift_gate import evaluate_drift
from post_optimizer.helpers import (
    clean_tweet_text,
    find_banned_phrases,
    has_ai_preamble,
    strip_leading_numbering,
    tweet_effective_length,
)
from post_optimizer.models import (
    DriftRulesConfig,
    PlatformProfile,
    RegisterPack,
    ValidationResult,
)


class PostValidator:
    """Deterministic platform constraint gate enforced before scoring or accepting outputs."""

    @staticmethod
    def validate_single(
        text: str,
        platform: PlatformProfile,
        custom_max_chars: Optional[int] = None,
        strip_numbering: bool = False,
        banned_phrases: Optional[Sequence[str]] = None,
        register_pack: Optional[RegisterPack] = None,
        drift_rules: Optional[DriftRulesConfig] = None,
        enable_ngram_override: Optional[bool] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> ValidationResult:
        max_chars = (
            custom_max_chars if custom_max_chars is not None else platform.max_chars
        )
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

        matched_banned = find_banned_phrases(cleaned, banned_phrases)
        if matched_banned:
            errors.append(
                f"Contains banned phrase(s) from Fact Vault: {', '.join(matched_banned)}; remove them completely."
            )

        if register_pack is not None or drift_rules is not None:
            drift = evaluate_drift(
                cleaned,
                register_pack=register_pack,
                drift_rules=drift_rules,
                enable_ngram_override=enable_ngram_override,
                warmth_level=warmth_level,
                language=language,
            )
            errors.extend(drift.errors)
            warnings.extend(drift.warnings)
            if drift.repair_hint and not drift.is_clean:
                warnings.append(drift.repair_hint)

        eff_len = tweet_effective_length(
            cleaned, counts_urls_as_23=platform.counts_urls_as_23
        )
        if eff_len > max_chars:
            overflow = eff_len - max_chars
            errors.append(
                f"Exceeds character limit ({eff_len}/{max_chars} chars); cut at least {overflow} chars without dropping facts."
            )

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
        banned_phrases: Optional[Sequence[str]] = None,
        register_pack: Optional[RegisterPack] = None,
        drift_rules: Optional[DriftRulesConfig] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> ValidationResult:
        max_chars = (
            custom_max_chars if custom_max_chars is not None else platform.max_chars
        )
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
            # Per-slide check enforces limits, preambles, banned phrases & anti-bot templates
            # without running formal/n-gram drift scoring on individual short slides.
            res = PostValidator.validate_single(
                part,
                platform=platform,
                custom_max_chars=max_chars,
                strip_numbering=True,
                banned_phrases=banned_phrases,
                register_pack=None,
                drift_rules=None,
            )
            max_seen = max(max_seen, res.effective_length)
            for err in res.errors:
                errors.append(f"{platform.item_label} #{idx + 1}: {err}")

        if register_pack is not None or drift_rules is not None:
            joined = "\n\n".join(cleaned_parts)
            drift = evaluate_drift(
                joined,
                register_pack=register_pack,
                drift_rules=drift_rules,
                warmth_level=warmth_level,
                language=language,
            )
            errors.extend(drift.errors)
            warnings.extend(drift.warnings)
            if drift.repair_hint and not drift.is_clean:
                warnings.append(drift.repair_hint)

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
    banned_phrases: Optional[Sequence[str]] = None,
) -> Callable[[dict, dspy.Prediction], float]:
    """Unified platform-aware reward function (used by GEPA feedback metric)."""

    def _reward(args: dict, pred: dspy.Prediction) -> float:
        raw_text = getattr(pred, "improved_tweet", "")
        text = clean_tweet_text(str(raw_text))
        if not text:
            return 0.0
        if has_ai_preamble(text):
            return 0.1
        if find_banned_phrases(text, banned_phrases):
            return 0.05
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


def copy_lm_preserving_temp(lm: Any, rollout_offset: int) -> Any:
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


@contextmanager
def repair_lm_context(
    active_lm: Any,
    rollout_offset: int,
    *,
    temperature_override: Optional[float] = None,
) -> Iterator[Any]:
    """
    Run a repair/retry LM call on an isolated copy with a fresh rollout_id while merging
    newly recorded `.history` entries back into `active_lm.history` on exit (even on error),
    so `collect_lm_history_usage` accurately accounts for repair/retry tokens and USD cost.
    """
    if active_lm is None:
        yield None
        return

    if temperature_override is not None:
        child_lm = active_lm.copy(
            temperature=temperature_override,
            rollout_id=rollout_offset,
        )
    else:
        child_lm = copy_lm_preserving_temp(active_lm, rollout_offset)

    child_history = getattr(child_lm, "history", None)
    start_len = len(child_history) if isinstance(child_history, list) else 0
    try:
        with dspy.context(lm=child_lm):
            yield child_lm
    finally:
        parent_history = getattr(active_lm, "history", None)
        new_history = getattr(child_lm, "history", None)
        if (
            isinstance(parent_history, list)
            and isinstance(new_history, list)
            and child_lm is not active_lm
            and parent_history is not new_history
            and len(new_history) > start_len
        ):
            parent_history.extend(new_history[start_len:])


def run_with_optional_stream(
    module: dspy.Module,
    field_name: str,
    on_stream_chunk: Optional[Callable[[str], None]] = None,
    enable_streaming: bool = False,
    **kwargs: Any,
) -> dspy.Prediction:
    """
    Run a DSPy module with optional live streaming without double-billing.
    - If `streamify` setup itself is unsupported before any request starts, falls back cleanly.
    - If streaming already emitted chunks (mid-stream interruption), never silently fires a
      second unstreamed LLM call; returns partial prediction if present or re-raises cleanly.
    """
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
    except Exception:
        # Streaming wrapper setup failed before any LM call was dispatched
        return module(**kwargs)

    buffer = ""
    chunks_received = False
    final_pred: Optional[dspy.Prediction] = None

    try:
        for chunk in stream_fn(**kwargs):
            if isinstance(chunk, StreamResponse):
                piece = getattr(chunk, "chunk", "") or ""
                if piece:
                    chunks_received = True
                    buffer += piece
                    on_stream_chunk(buffer)
            elif isinstance(chunk, dspy.Prediction):
                final_pred = chunk
    except Exception as exc:
        if chunks_received:
            # Never double-bill by silently re-running an unstreamed call after tokens were sent
            raise RuntimeError(
                f"Live stream interrupted after receiving partial output: {exc}"
            ) from exc
        raise

    if final_pred is not None:
        return final_pred

    if chunks_received and buffer.strip():
        return dspy.Prediction(**{field_name: buffer.strip()})

    raise RuntimeError("Live stream completed without returning a prediction.")
