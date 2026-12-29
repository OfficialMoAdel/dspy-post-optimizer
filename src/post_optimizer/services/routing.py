"""Smart Route service recommending the optimal Anchor platform and Cascade targets."""

from typing import Any, Dict, List, Optional, Sequence

import dspy

from post_optimizer.config.container import AppContainer
from post_optimizer.constants import DEFAULT_ADAPTER
from post_optimizer.core.router import ContentRouterModule
from post_optimizer.core.telemetry import collect_lm_history_usage, snapshot_lm_history
from post_optimizer.lm_factory import get_dspy_adapter
from post_optimizer.models import ModelPricing, PersonaPreset, RouteRecommendation, TokenUsage


def recommend_content_route(
    *,
    input_text: str,
    active_platform_ids: Sequence[str],
    persona: PersonaPreset,
    router_lm: dspy.LM,
    adapter: Optional[Any] = None,
    adapter_key: Optional[str] = None,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
    usage_out: Optional[List[TokenUsage]] = None,
    router_module: Optional[ContentRouterModule] = None,
    container: Optional[AppContainer] = None,
) -> RouteRecommendation:
    """Analyze an idea and return a `RouteRecommendation` in one LM call."""
    if not active_platform_ids:
        raise ValueError("active_platform_ids must contain at least one platform ID.")
    resolved_adapter = adapter
    if resolved_adapter is None:
        if container is not None:
            resolved_adapter = container.get_adapter(adapter_key or DEFAULT_ADAPTER)
        elif adapter_key is not None:
            resolved_adapter = get_dspy_adapter(adapter_key)
    router = router_module or ContentRouterModule()
    ctx_kwargs: dict[str, Any] = {"lm": router_lm, "track_usage": True}
    if resolved_adapter is not None:
        ctx_kwargs["adapter"] = resolved_adapter
    snap = snapshot_lm_history(router_lm)
    with dspy.context(**ctx_kwargs):
        rec = router(
            input_text=input_text.strip(),
            active_platform_ids=list(active_platform_ids),
            persona=persona,
        )
    if usage_out is not None:
        usage_out.append(
            collect_lm_history_usage(
                snap,
                router_lm,
                fallback_usage=getattr(router, "last_usage", None),
                pricing_map=pricing_map,
            )
        )
    return rec
