"""Pure leaf rubric normalization and platform-aware length helpers (depends only on models + shared.text)."""

from typing import Any, Dict, List, Optional, Sequence, Union

from post_optimizer.models import CategoryConfig, PlatformProfile
from post_optimizer.shared.text import tweet_effective_length


def normalize_categories(
    categories: Sequence[Union[CategoryConfig, Dict[str, Any], str]],
) -> List[CategoryConfig]:
    """Normalize heterogeneous category inputs into validated `CategoryConfig` items."""
    normalized: List[CategoryConfig] = []
    for item in categories:
        if isinstance(item, CategoryConfig):
            normalized.append(item)
        elif isinstance(item, dict):
            normalized.append(CategoryConfig(**item))
        elif isinstance(item, str) and item.strip():
            raw = item.strip()
            if " - " in raw:
                name, desc = raw.split(" - ", 1)
                normalized.append(
                    CategoryConfig(name=name.strip(), description=desc.strip())
                )
            else:
                normalized.append(CategoryConfig(name=raw, description=""))
    return normalized


def platform_effective_length(
    text: str, platform: Optional[PlatformProfile] = None
) -> int:
    """Compute effective character length respecting X's 23-char t.co URL rule when applicable."""
    counts_23 = platform.counts_urls_as_23 if platform is not None else True
    return tweet_effective_length(text, counts_urls_as_23=counts_23)
