"""Isolated per-LM history token accounting and USD cost calculation (zero Streamlit dependency)."""

from typing import Any, Dict, Optional, Sequence, Tuple, Union

from post_optimizer.models import ModelPricing, TokenUsage


def _parse_usage_obj(raw_usage: Any) -> Tuple[int, int, int]:
    if raw_usage is None:
        return 0, 0, 0
    if isinstance(raw_usage, dict):
        p = int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0)
        c = int(
            raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0
        )
        t = int(raw_usage.get("total_tokens") or (p + c))
        return p, c, t
    p = int(
        getattr(raw_usage, "prompt_tokens", None)
        or getattr(raw_usage, "input_tokens", None)
        or 0
    )
    c = int(
        getattr(raw_usage, "completion_tokens", None)
        or getattr(raw_usage, "output_tokens", None)
        or 0
    )
    t = int(getattr(raw_usage, "total_tokens", None) or (p + c))
    return p, c, t


def _is_entry_cache_hit(entry: Dict[str, Any]) -> bool:
    """Accurately detect cache hits without mistaking zero-usage free models for cache hits."""
    if entry.get("cache_hit") is True:
        return True
    resp = entry.get("response")
    if isinstance(resp, dict):
        if resp.get("cache_hit") is True:
            return True
        hidden = resp.get("_hidden_params")
        if isinstance(hidden, dict) and hidden.get("cache_hit") is True:
            return True
    elif resp is not None:
        if getattr(resp, "cache_hit", False) is True:
            return True
        hidden = getattr(resp, "_hidden_params", None)
        if isinstance(hidden, dict) and hidden.get("cache_hit") is True:
            return True
    return False


def _entry_cost_usd(
    entry: Dict[str, Any],
    prompt_tokens: int,
    completion_tokens: int,
    lm_model: str = "",
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> float:
    raw_cost = entry.get("cost")
    if isinstance(raw_cost, (int, float)) and raw_cost > 0:
        return float(raw_cost)
    if pricing_map and lm_model:
        pricing = pricing_map.get(lm_model)
        if pricing is not None and not pricing.is_free:
            return (
                prompt_tokens * pricing.prompt_per_token
                + completion_tokens * pricing.completion_per_token
            )
    return 0.0


def _usage_from_history_entries(
    entries: Sequence[Any],
    lm_model: str = "",
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> TokenUsage:
    prompt_t = 0
    comp_t = 0
    total_t = 0
    calls = 0
    cached_calls = 0
    cost_usd = 0.0

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        usage_raw = entry.get("usage")
        if not usage_raw:
            resp = entry.get("response")
            if isinstance(resp, dict):
                usage_raw = resp.get("usage")
            elif resp is not None:
                usage_raw = getattr(resp, "usage", None)

        p, c, t = _parse_usage_obj(usage_raw)
        is_cached = _is_entry_cache_hit(entry)
        if is_cached:
            cached_calls += 1
        elif t > 0:
            prompt_t += p
            comp_t += c
            total_t += t
            calls += 1
            entry_model = str(entry.get("model") or lm_model or "")
            cost_usd += _entry_cost_usd(
                entry, p, c, lm_model=entry_model, pricing_map=pricing_map
            )
        else:
            calls += 1

    return TokenUsage(
        prompt_tokens=prompt_t,
        completion_tokens=comp_t,
        total_tokens=total_t,
        calls=calls,
        cached_calls=cached_calls,
        cost_usd=round(cost_usd, 8),
    )


def snapshot_lm_history(*lms: Any) -> Dict[int, int]:
    """Snapshot per-LM isolated history lengths (never touches process-global GLOBAL_HISTORY)."""
    per_lm: Dict[int, int] = {}
    for lm in lms:
        if lm is not None and hasattr(lm, "history") and isinstance(lm.history, list):
            per_lm[id(lm)] = len(lm.history)
    return per_lm


def collect_lm_history_usage(
    snapshot: Union[Dict[int, int], Tuple[int, Dict[int, int]]],
    *lms: Any,
    fallback_usage: Optional[TokenUsage] = None,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> TokenUsage:
    """Collect token usage and USD cost strictly from isolated per-LM `.history` slices."""
    per_lm_start = snapshot[1] if isinstance(snapshot, tuple) else snapshot

    combined = TokenUsage()
    seen_lm_ids: set[int] = set()
    for lm in lms:
        if lm is None or id(lm) in seen_lm_ids:
            continue
        seen_lm_ids.add(id(lm))
        if hasattr(lm, "history") and isinstance(lm.history, list):
            start_idx = per_lm_start.get(id(lm), 0)
            if len(lm.history) > start_idx:
                lm_model = str(getattr(lm, "model", "") or "")
                combined = combined + _usage_from_history_entries(
                    lm.history[start_idx:],
                    lm_model=lm_model,
                    pricing_map=pricing_map,
                )

    if combined.total_tokens > 0 or combined.cached_calls > 0 or combined.calls > 0:
        return combined
    if fallback_usage is not None:
        if pricing_map and fallback_usage.cost_usd == 0.0 and fallback_usage.total_tokens > 0:
            for lm in lms:
                lm_model = str(getattr(lm, "model", "") or "")
                if lm_model in pricing_map and not pricing_map[lm_model].is_free:
                    p = pricing_map[lm_model]
                    cost = (
                        fallback_usage.prompt_tokens * p.prompt_per_token
                        + fallback_usage.completion_tokens * p.completion_per_token
                    )
                    return fallback_usage.model_copy(update={"cost_usd": round(cost, 8)})
        return fallback_usage
    return TokenUsage()


def extract_prediction_usage(pred: Any) -> TokenUsage:
    """Extract token usage directly from a DSPy Prediction's `get_lm_usage()`."""
    if pred is None or not hasattr(pred, "get_lm_usage"):
        return TokenUsage()
    try:
        raw_usage = pred.get_lm_usage()
    except Exception:
        return TokenUsage()

    if not isinstance(raw_usage, dict) or not raw_usage:
        return TokenUsage()

    prompt_t = 0
    comp_t = 0
    total_t = 0
    calls = 0
    for stats in raw_usage.values():
        p, c, t = _parse_usage_obj(stats)
        if t > 0:
            prompt_t += p
            comp_t += c
            total_t += t
            calls += 1

    return TokenUsage(
        prompt_tokens=prompt_t,
        completion_tokens=comp_t,
        total_tokens=total_t,
        calls=calls,
    )
