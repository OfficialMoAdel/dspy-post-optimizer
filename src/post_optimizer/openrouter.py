"""
Pure Python OpenRouter catalog and USD pricing utilities (zero Streamlit dependency).
"""

import json
import urllib.request
from typing import Dict, List, Optional, Tuple

from post_optimizer.constants import AVAILABLE_MODELS, OPENROUTER_API_BASE
from post_optimizer.models import ModelPricing, TokenUsage


def is_free_model_id(model_id: str) -> bool:
    """Return True if an OpenRouter model ID refers to a free-tier model."""
    lower = (model_id or "").strip().lower()
    return lower == "openrouter/openrouter/free" or lower.endswith(":free")


def fetch_openrouter_catalog(
    free_only: bool = False,
) -> Tuple[Dict[str, str], Dict[str, ModelPricing]]:
    """
    Fetch OpenRouter model catalog along with per-token USD pricing.
    Returns (label_to_dspy_id, dspy_id_to_pricing).
    """
    url = f"{OPENROUTER_API_BASE}/models"
    req = urllib.request.Request(
        url, headers={"User-Agent": "dspy-social-optimizer/9.0"}
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_models = payload.get("data", [])
        if not isinstance(raw_models, list) or not raw_models:
            return dict(AVAILABLE_MODELS), {}

        free_entries: List[Tuple[str, str]] = []
        paid_entries: List[Tuple[str, str]] = []
        pricing_map: Dict[str, ModelPricing] = {}

        for m in raw_models:
            model_id = (m.get("id") or "").strip()
            if not model_id:
                continue

            lower_id = model_id.lower()
            if any(
                skip in lower_id
                for skip in ("embed", "rerank", "transcribe", "whisper", "tts")
            ):
                continue

            pricing_raw = m.get("pricing") or {}
            try:
                p_prompt = float(pricing_raw.get("prompt", -1))
                p_comp = float(pricing_raw.get("completion", -1))
            except (TypeError, ValueError):
                p_prompt, p_comp = -1.0, -1.0

            is_free = (
                model_id == "openrouter/free"
                or model_id.endswith(":free")
                or (p_prompt == 0.0 and p_comp == 0.0)
            )

            name = (m.get("name") or model_id).strip()
            dspy_id = f"openrouter/{model_id}"
            pricing_map[dspy_id] = ModelPricing(
                prompt_per_token=max(0.0, p_prompt) if not is_free else 0.0,
                completion_per_token=max(0.0, p_comp) if not is_free else 0.0,
                is_free=is_free,
            )

            if is_free:
                label = f"🆓 {name} [{model_id}]"
                free_entries.append((label, dspy_id))
            elif not free_only:
                label = f"{name} [{model_id}]"
                paid_entries.append((label, dspy_id))

        free_entries.sort(
            key=lambda item: (
                0 if item[1] == "openrouter/openrouter/free" else 1,
                item[0].lower(),
            )
        )
        paid_entries.sort(key=lambda item: item[0].lower())

        result: Dict[str, str] = {}
        for label, dspy_id in free_entries + paid_entries:
            result[label] = dspy_id

        if result:
            return result, pricing_map
        return dict(AVAILABLE_MODELS), {}
    except Exception:
        return dict(AVAILABLE_MODELS), {}


def fetch_openrouter_models(free_only: bool = False) -> Dict[str, str]:
    """Backwards-compatible wrapper returning only the label->model_id mapping."""
    models, _ = fetch_openrouter_catalog(free_only=free_only)
    return models


def estimate_usage_cost(
    usage: TokenUsage,
    model_id: str,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> float:
    """Estimate USD cost for a TokenUsage record given OpenRouter pricing."""
    if not pricing_map or not model_id:
        return usage.cost_usd
    pricing = pricing_map.get(model_id)
    if pricing is None or pricing.is_free:
        return 0.0
    return round(
        usage.prompt_tokens * pricing.prompt_per_token
        + usage.completion_tokens * pricing.completion_per_token,
        8,
    )
