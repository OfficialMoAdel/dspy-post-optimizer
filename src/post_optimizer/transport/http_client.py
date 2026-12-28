"""
SSRF-hardened HTTP transport layer (zero business logic, zero Streamlit dependency).
Handles URL scheme/host/IP validation, DNS rebinding defense, bounded streaming reads,
and hop-validated redirect following.
"""

import ipaddress
import socket
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Union
from urllib.parse import urljoin, urlparse

import requests

from post_optimizer.constants import INGEST_MAX_BYTES, INGEST_TIMEOUT_SEC

USER_AGENT = "ContentStudioBot/1.0"

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata",
}


class HttpTransportError(RuntimeError):
    """Structured transport error raised on SSRF violation, redirect cap, or network failure."""


class HttpFetcher(Protocol):
    """Protocol for safe outbound HTTP GET transport implementations."""

    def get(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout: int = INGEST_TIMEOUT_SEC,
        max_bytes: int = INGEST_MAX_BYTES,
    ) -> Tuple[int, str, Dict[str, str]]: ...


def _is_disallowed_ip(
    ip_obj: Union[ipaddress.IPv4Address, ipaddress.IPv6Address],
) -> bool:
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def validate_public_url(
    url: str,
    resolver: Optional[Callable[..., Any]] = None,
) -> str:
    """Validate scheme, hostname, and resolved IP addresses to prevent SSRF attacks."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise HttpTransportError("URL is empty.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise HttpTransportError(
            f"Unsupported URL scheme '{parsed.scheme or 'none'}'. Only http and https are allowed."
        )
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise HttpTransportError("URL must include a valid public hostname.")

    if (
        host in _BLOCKED_HOSTNAMES
        or host.endswith(".local")
        or host.endswith(".internal")
        or host.endswith(".localhost")
    ):
        raise HttpTransportError(f"Blocked internal/local hostname: {host}")

    # Direct IP literal check
    try:
        ip_literal = ipaddress.ip_address(host)
        if _is_disallowed_ip(ip_literal):
            raise HttpTransportError(f"Blocked non-public IP address: {host}")
        return cleaned
    except ValueError:
        pass

    # DNS resolution check (guards against DNS rebinding to private/metadata IPs)
    resolve_fn = resolver or socket.getaddrinfo
    try:
        infos = resolve_fn(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError as exc:
        raise HttpTransportError(f"Could not resolve hostname '{host}': {exc}") from exc

    resolved_ips: List[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            resolved_ips.append(str(sockaddr[0]))

    if not resolved_ips:
        raise HttpTransportError(f"Hostname '{host}' resolved to no IP addresses.")

    for ip_str in resolved_ips:
        clean_ip = ip_str.split("%", 1)[0].strip()
        try:
            ip_obj = ipaddress.ip_address(clean_ip)
        except ValueError as exc:
            raise HttpTransportError(
                f"Blocked hostname '{host}' resolving to unparseable IP ({ip_str})."
            ) from exc
        if _is_disallowed_ip(ip_obj):
            raise HttpTransportError(
                f"Blocked hostname '{host}' resolving to non-public IP ({ip_str})."
            )

    return cleaned


def read_bounded_response_text(resp: Any, max_bytes: int) -> str:
    """Read HTTP response text safely without buffering unbounded payloads into RAM."""
    iter_content = getattr(resp, "iter_content", None)
    if callable(iter_content):
        buf = bytearray()
        try:
            for chunk in iter_content(chunk_size=65536):
                if not chunk:
                    continue
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8", errors="replace")
                remaining = max_bytes - len(buf)
                if remaining <= 0:
                    break
                buf.extend(chunk[:remaining])
                if len(buf) >= max_bytes:
                    break
        finally:
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                close_fn()
        return bytes(buf).decode("utf-8", errors="replace")

    raw_content = getattr(resp, "content", None)
    if isinstance(raw_content, (bytes, bytearray)):
        if len(raw_content) > max_bytes:
            raw_content = raw_content[:max_bytes]
        return bytes(raw_content).decode("utf-8", errors="replace")
    return str(getattr(resp, "text", "") or "")[:max_bytes]


def safe_http_get(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = INGEST_TIMEOUT_SEC,
    max_bytes: int = INGEST_MAX_BYTES,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
    user_agent: str = USER_AGENT,
) -> Tuple[int, str, Dict[str, str]]:
    """Fetch a public URL safely with SSRF checks on initial URL & redirects, plus bounded streaming."""
    safe_url = validate_public_url(url, resolver=resolver)
    req_headers = {"User-Agent": user_agent}
    if headers:
        req_headers.update(headers)

    getter = http_get or requests.get
    current_url = safe_url
    resp = None
    max_redirects = 3

    for hop in range(max_redirects + 1):
        try:
            resp = getter(
                current_url,
                headers=req_headers,
                timeout=timeout,
                allow_redirects=False,
                stream=True,
            )
        except requests.RequestException as exc:
            raise HttpTransportError(
                f"HTTP request failed for '{current_url}': {exc}"
            ) from exc
        except OSError as exc:
            raise HttpTransportError(
                f"Network error while fetching '{current_url}': {exc}"
            ) from exc

        status = int(getattr(resp, "status_code", 200))
        resp_headers = dict(getattr(resp, "headers", {}) or {})
        if status in (301, 302, 303, 307, 308):
            location = (
                resp_headers.get("Location") or resp_headers.get("location") or ""
            ).strip()
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                close_fn()
            if not location:
                break
            if hop >= max_redirects:
                raise HttpTransportError(
                    f"Too many HTTP redirects (>{max_redirects}) while fetching '{url}'."
                )
            resolved_next = urljoin(current_url, location)
            current_url = validate_public_url(resolved_next, resolver=resolver)
            continue
        break

    assert resp is not None
    status = int(getattr(resp, "status_code", 200))
    resp_headers = dict(getattr(resp, "headers", {}) or {})
    text = read_bounded_response_text(resp, max_bytes=max_bytes)
    return status, text, resp_headers


class RequestsHttpFetcher:
    """Default `HttpFetcher` implementation backed by `safe_http_get`."""

    def __init__(
        self,
        *,
        http_get: Optional[Callable[..., Any]] = None,
        resolver: Optional[Callable[..., Any]] = None,
        user_agent: str = USER_AGENT,
    ) -> None:
        self._http_get = http_get
        self._resolver = resolver
        self._user_agent = user_agent

    def get(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout: int = INGEST_TIMEOUT_SEC,
        max_bytes: int = INGEST_MAX_BYTES,
    ) -> Tuple[int, str, Dict[str, str]]:
        return safe_http_get(
            url,
            headers=headers,
            timeout=timeout,
            max_bytes=max_bytes,
            http_get=self._http_get,
            resolver=self._resolver,
            user_agent=self._user_agent,
        )
