"""Outbound integration adapters for external APIs and web sources (zero Streamlit dependency)."""

from post_optimizer.clients.github_client import (
    extract_github_owner_repo,
    fetch_github_repo,
)
from post_optimizer.clients.openrouter_client import (
    check_openrouter_reachability,
    estimate_usage_cost,
    fetch_openrouter_catalog,
    fetch_openrouter_models,
)
from post_optimizer.clients.web_article_client import fetch_web_article
from post_optimizer.clients.youtube_client import (
    extract_youtube_video_id,
    fetch_youtube_video,
)

__all__ = [
    "check_openrouter_reachability",
    "estimate_usage_cost",
    "extract_github_owner_repo",
    "extract_youtube_video_id",
    "fetch_github_repo",
    "fetch_openrouter_catalog",
    "fetch_openrouter_models",
    "fetch_web_article",
    "fetch_youtube_video",
]
