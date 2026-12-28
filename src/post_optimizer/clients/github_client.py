"""Outbound GitHub API client for repository metadata and README retrieval."""

import base64
import json
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from post_optimizer.transport.http_client import HttpTransportError, safe_http_get

_GITHUB_RESERVED_OWNERS = {
    "about",
    "collections",
    "contact",
    "customer-stories",
    "enterprise",
    "events",
    "explore",
    "features",
    "issues",
    "login",
    "marketplace",
    "new",
    "notifications",
    "orgs",
    "pricing",
    "pulls",
    "search",
    "security",
    "settings",
    "signup",
    "sponsors",
    "topics",
    "trending",
}


def extract_github_owner_repo(url: str) -> Optional[Tuple[str, str]]:
    """Extract `(owner, repo)` from a GitHub repository URL, or `None` if not a repo URL."""
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    if host not in ("github.com", "www.github.com"):
        return None
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        return None
    owner, repo = parts[0], parts[1]
    if owner.lower() in _GITHUB_RESERVED_OWNERS:
        return None
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo:
        return None
    return owner, repo


def fetch_github_repo(
    url: str,
    *,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Fetch GitHub repository metadata and decoded README text via the safe HTTP transport."""
    pair = extract_github_owner_repo(url)
    if not pair:
        raise HttpTransportError("Invalid GitHub repository URL.")
    owner, repo = pair
    warnings: List[str] = []
    api_headers = {"Accept": "application/vnd.github+json"}
    api_base = "https://api.github.com/repos"

    meta_status, meta_text, _ = safe_http_get(
        f"{api_base}/{owner}/{repo}",
        headers=api_headers,
        http_get=http_get,
        resolver=resolver,
    )
    repo_meta: Dict[str, Any] = {}
    if meta_status == 200:
        try:
            parsed_meta = json.loads(meta_text)
            if isinstance(parsed_meta, dict):
                repo_meta = parsed_meta
            else:
                warnings.append("Unexpected GitHub repository metadata JSON shape.")
        except Exception:
            warnings.append("Could not parse GitHub repository metadata JSON.")
    else:
        warnings.append(f"GitHub repo API returned HTTP {meta_status}.")

    readme_text = ""
    rm_status, rm_body, _ = safe_http_get(
        f"{api_base}/{owner}/{repo}/readme",
        headers=api_headers,
        http_get=http_get,
        resolver=resolver,
    )
    if rm_status == 200:
        try:
            rm_json = json.loads(rm_body)
        except json.JSONDecodeError:
            readme_text = rm_body
        else:
            if isinstance(rm_json, dict) and rm_json.get("content"):
                try:
                    readme_text = base64.b64decode(rm_json["content"]).decode(
                        "utf-8", errors="replace"
                    )
                except Exception:
                    warnings.append("Could not decode GitHub README base64 content.")
            else:
                warnings.append("GitHub README response had no base64 content.")
    else:
        warnings.append(f"GitHub README unavailable (HTTP {rm_status}).")

    if meta_status != 200 and rm_status != 200:
        raise HttpTransportError(
            f"GitHub repository '{owner}/{repo}' could not be fetched "
            f"(metadata HTTP {meta_status}, README HTTP {rm_status})."
        )

    return {
        "owner": owner,
        "repo": repo,
        "repo_meta": repo_meta,
        "readme_text": readme_text,
        "warnings": warnings,
    }
