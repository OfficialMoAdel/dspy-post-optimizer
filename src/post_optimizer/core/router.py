"""
Smart Content Router recommending Anchor & Cascade platforms with normalized ID matching.
"""

from typing import Any, List, Optional, Sequence

import dspy

from post_optimizer.helpers import extract_prediction_usage
from post_optimizer.models import PersonaPreset, RouteRecommendation, TokenUsage
from post_optimizer.platforms import get_platform_profile


def normalize_platform_id(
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
    for pid in active_platform_ids:
        if pid in text:
            return pid
    return None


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
            normalize_platform_id(
                getattr(res, "recommended_anchor", ""), active_platform_ids
            )
            or active_platform_ids[0]
        )

        raw_cascade = getattr(res, "recommended_cascade", []) or []
        if isinstance(raw_cascade, str):
            raw_cascade = [part.strip() for part in raw_cascade.split(",")]

        cascade: List[str] = []
        for raw_item in raw_cascade:
            pid = normalize_platform_id(raw_item, active_platform_ids)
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
