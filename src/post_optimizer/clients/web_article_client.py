"""Outbound web article HTTP client backed by the SSRF-safe HTTP transport."""

from typing import Any, Callable, Dict, Optional, Tuple

from post_optimizer.transport.http_client import HttpTransportError, safe_http_get


def fetch_web_article(
    url: str,
    *,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
) -> Tuple[str, Dict[str, str]]:
    """Fetch a public web article's response body and headers, failing on HTTP >= 400."""
    status, body_text, headers = safe_http_get(
        url,
        headers={"Accept": "text/html,application/xhtml+xml,text/plain;q=0.9"},
        http_get=http_get,
        resolver=resolver,
    )
    if status >= 400:
        raise HttpTransportError(f"URL returned HTTP {status}.")
    return body_text, headers
