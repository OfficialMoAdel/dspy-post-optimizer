"""Smart Route service recommending the optimal Anchor platform and Cascade targets."""

from typing import Any, Optional, Sequence

import dspy

from post_optimizer.config.container import AppContainer
from post_optimizer.core.router import ContentRouterModule
from post_optimizer.models import PersonaPreset, RouteRecommendation
from post_optimizer.services.workspaces import resolve_container


def recommend_content_route(
    *,
    input_text: str,
    active_platform_ids: Sequence[str],
    persona: PersonaPreset,
    router_lm: dspy.LM,
    adapter: Optional[Any] = None,
    router_module: Optional[ContentRouterModule] = None,
    container: Optional[AppContainer] = None,
) -> RouteRecommendation:
    """Analyze an idea and return a `RouteRecommendation` in one LM call."""
    _ = container
    router = router_module or ContentRouterModule()
    ctx_kwargs: dict[str, Any] = {"lm": router_lm, "track_usage": True}
    if adapter is not None:
        ctx_kwargs["adapter"] = adapter
    with dspy.context(**ctx_kwargs):
        return router(
            input_text=input_text.strip(),
            active_platform_ids=list(active_platform_ids),
            persona=persona,
        )


def resolve_adapter_for_route(
    adapter_key: str, *, container: Optional[AppContainer] = None
) -> Any:
    return resolve_container(container).get_adapter(adapter_key)
