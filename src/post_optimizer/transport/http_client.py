"""
SSRF-hardened HTTP transport layer (zero business logic, zero Streamlit dependency).
Handles URL scheme/host/IP validation, DNS rebinding defense, bounded streaming reads,
and hop-validated redirect following.
"""

import ipaddress
import logging
import os
import socket
import sys
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union
from urllib.parse import urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError
from urllib3.util import connection as urllib3_connection

from post_optimizer.constants import INGEST_MAX_BYTES, INGEST_TIMEOUT_SEC

logger = logging.getLogger(__name__)

USER_AGENT = "ContentStudioBot/1.0"
_INGEST_ALLOW_PROXY_ENV = "POST_OPTIMIZER_INGEST_ALLOW_PROXY"
_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata",
}
_LAST_WARNED_PROXY_SIG: Optional[Tuple[Tuple[str, str], ...]] = None


def _allow_ingest_proxy() -> bool:
    return (
        os.environ.get(_INGEST_ALLOW_PROXY_ENV, "").strip().lower()
        in ("1", "true", "yes")
    )


def _active_proxy_env_sig() -> Tuple[Tuple[str, str], ...]:
    pairs: List[Tuple[str, str]] = []
    for key in _PROXY_ENV_KEYS:
        val = (os.environ.get(key) or "").strip()
        if val:
            pairs.append((key, val))
    return tuple(pairs)


def _has_env_proxy() -> bool:
    return bool(_active_proxy_env_sig())


def _resolve_env_ca_bundle() -> Optional[str]:
    for key in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        val = (os.environ.get(key) or "").strip()
        if val:
            return val
    return None


def _log_proxy_bypass_warning(allow_proxy: bool) -> None:
    """Emit the proxy SSRF-weakening warning once per active proxy env configuration."""
    global _LAST_WARNED_PROXY_SIG
    proxy_sig = _active_proxy_env_sig() if allow_proxy else ()
    if not proxy_sig:
        _LAST_WARNED_PROXY_SIG = None
        return
    if proxy_sig != _LAST_WARNED_PROXY_SIG:
        _LAST_WARNED_PROXY_SIG = proxy_sig
        logger.warning(
            "%s is enabled with an environment proxy configured; outbound ingest "
            "requests will route through the proxy and bypass IP-pinned DNS-rebinding defense.",
            _INGEST_ALLOW_PROXY_ENV,
        )
    else:
        logger.debug(
            "%s active with environment proxy; routing outbound ingest request via proxy.",
            _INGEST_ALLOW_PROXY_ENV,
        )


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


_SENSITIVE_REDIRECT_HEADERS = frozenset(
    {"authorization", "cookie", "proxy-authorization"}
)


def _validate_and_resolve_public_url(
    url: str,
    resolver: Optional[Callable[..., Any]] = None,
) -> Tuple[str, List[str]]:
    """
    Validate scheme, hostname, port, and all resolved IP addresses to prevent SSRF attacks.
    Returns `(cleaned_url, validated_public_ips)` so outbound connections can pin to the
    exact validated IP(s) without a second DNS resolution (closing DNS-rebinding TOCTOU).
    """
    cleaned = (url or "").strip()
    if not cleaned:
        raise HttpTransportError("URL is empty.")

    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise HttpTransportError(f"Malformed URL '{cleaned}': {exc}") from exc

    if parsed.scheme not in ("http", "https"):
        raise HttpTransportError(
            f"Unsupported URL scheme '{parsed.scheme or 'none'}'. Only http and https are allowed."
        )
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise HttpTransportError("URL must include a valid public hostname.")

    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise HttpTransportError(f"Invalid port in URL '{cleaned}': {exc}") from exc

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
        return cleaned, [str(ip_literal)]
    except ValueError:
        pass

    # DNS resolution check (guards against DNS rebinding to private/metadata IPs)
    resolve_fn = resolver or socket.getaddrinfo
    try:
        infos = resolve_fn(host, port)
    except OSError as exc:
        raise HttpTransportError(f"Could not resolve hostname '{host}': {exc}") from exc

    resolved_ips: List[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            resolved_ips.append(str(sockaddr[0]))

    if not resolved_ips:
        raise HttpTransportError(f"Hostname '{host}' resolved to no IP addresses.")

    validated_ips: List[str] = []
    seen_ips: set[str] = set()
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
        norm_ip = str(ip_obj)
        if norm_ip not in seen_ips:
            seen_ips.add(norm_ip)
            validated_ips.append(norm_ip)

    return cleaned, validated_ips


def validate_public_url(
    url: str,
    resolver: Optional[Callable[..., Any]] = None,
) -> str:
    """Validate scheme, hostname, and resolved IP addresses to prevent SSRF attacks."""
    cleaned, _ = _validate_and_resolve_public_url(url, resolver=resolver)
    return cleaned


def _url_origin(url: str) -> Tuple[str, str, int]:
    """Return `(scheme, hostname, effective_port)` for cross-origin redirect checks."""
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, host, port


def _connect_pinned_ips(
    conn: HTTPConnection,
    pinned_ips: Sequence[str],
) -> socket.socket:
    """Connect directly to pre-validated IP(s) while preserving `conn.host` for Host/SNI/cert checks."""
    last_exc: Optional[Exception] = None
    for ip in pinned_ips:
        try:
            sock = urllib3_connection.create_connection(
                (ip, conn.port),
                conn.timeout,
                source_address=conn.source_address,
                socket_options=conn.socket_options,
            )
            sys.audit("http.client.connect", conn, conn.host, conn.port)
            return sock
        except socket.timeout as exc:
            last_exc = ConnectTimeoutError(
                conn,
                f"Connection to {conn.host} timed out. (connect timeout={conn.timeout})",
            )
            last_exc.__cause__ = exc
        except OSError as exc:
            last_exc = NewConnectionError(
                conn, f"Failed to establish a new connection: {exc}"
            )
            last_exc.__cause__ = exc
    if last_exc is not None:
        raise last_exc
    raise NewConnectionError(conn, f"No validated IP addresses available for {conn.host}.")


class _PinnedIPHTTPAdapter(HTTPAdapter):
    """Requests HTTPAdapter pinning outbound TCP sockets to pre-validated public IP(s)."""

    def __init__(self, pinned_ips: Sequence[str], **kwargs: Any) -> None:
        self._pinned_ips: Tuple[str, ...] = tuple(pinned_ips)
        super().__init__(**kwargs)

    def init_poolmanager(
        self,
        connections: int,
        maxsize: int,
        block: bool = False,
        **pool_kwargs: Any,
    ) -> None:
        super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)
        pinned = self._pinned_ips

        class _PinnedHTTPConnection(HTTPConnection):
            def _new_conn(self) -> socket.socket:
                if getattr(self, "proxy", None) is not None:
                    return super()._new_conn()
                return _connect_pinned_ips(self, pinned)

        class _PinnedHTTPSConnection(HTTPSConnection):
            def _new_conn(self) -> socket.socket:
                if getattr(self, "proxy", None) is not None:
                    return super()._new_conn()
                return _connect_pinned_ips(self, pinned)

        class _PinnedHTTPPool(HTTPConnectionPool):
            ConnectionCls = _PinnedHTTPConnection

        class _PinnedHTTPSPool(HTTPSConnectionPool):
            ConnectionCls = _PinnedHTTPSConnection

        self.poolmanager.pool_classes_by_scheme = {
            "http": _PinnedHTTPPool,
            "https": _PinnedHTTPSPool,
        }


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
    """
    Fetch a public URL safely with SSRF checks, IP-pinned DNS defense, hop-validated redirects,
    and bounded streaming.

    By default, `requests.Session.trust_env` is disabled so ambient `HTTP(S)_PROXY` and `.netrc`
    entries cannot bypass SSRF IP pinning, while custom TLS trust roots from `REQUESTS_CA_BUNDLE`
    or `CURL_CA_BUNDLE` are still honored explicitly via `session.verify`.

    Setting `POST_OPTIMIZER_INGEST_ALLOW_PROXY=1|true|yes` re-enables `trust_env=True` for
    corporate proxy environments. Note that when an env proxy is active, `requests` routes via
    `urllib3.ProxyManager` (bypassing `_PinnedIPHTTPAdapter`) and the proxy re-resolves target
    hostnames, making local DNS validation advisory only and weakening DNS-rebinding TOCTOU defense.
    """
    current_url, current_ips = _validate_and_resolve_public_url(url, resolver=resolver)
    req_headers = {"User-Agent": user_agent}
    if headers:
        req_headers.update(headers)

    allow_proxy = _allow_ingest_proxy()
    env_ca_bundle = None if allow_proxy else _resolve_env_ca_bundle()
    if http_get is None:
        _log_proxy_bypass_warning(allow_proxy)

    resp: Any = None
    active_session: Optional[requests.Session] = None
    max_redirects = 3

    try:
        for hop in range(max_redirects + 1):
            if active_session is not None:
                active_session.close()
                active_session = None

            try:
                if http_get is not None:
                    resp = http_get(
                        current_url,
                        headers=dict(req_headers),
                        timeout=timeout,
                        allow_redirects=False,
                        stream=True,
                    )
                else:
                    active_session = requests.Session()
                    active_session.trust_env = allow_proxy
                    if env_ca_bundle is not None:
                        active_session.verify = env_ca_bundle
                    adapter = _PinnedIPHTTPAdapter(current_ips)
                    active_session.mount("http://", adapter)
                    active_session.mount("https://", adapter)
                    resp = active_session.get(
                        current_url,
                        headers=dict(req_headers),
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
                if not location:
                    break
                close_fn = getattr(resp, "close", None)
                if callable(close_fn):
                    close_fn()
                if hop >= max_redirects:
                    raise HttpTransportError(
                        f"Too many HTTP redirects (>{max_redirects}) while fetching '{url}'."
                    )
                resolved_next = urljoin(current_url, location)
                next_url, next_ips = _validate_and_resolve_public_url(
                    resolved_next, resolver=resolver
                )
                if _url_origin(next_url) != _url_origin(current_url):
                    for key in list(req_headers):
                        if key.lower() in _SENSITIVE_REDIRECT_HEADERS:
                            req_headers.pop(key, None)
                current_url = next_url
                current_ips = next_ips
                continue
            break

        assert resp is not None
        status = int(getattr(resp, "status_code", 200))
        resp_headers = dict(getattr(resp, "headers", {}) or {})
        try:
            text = read_bounded_response_text(resp, max_bytes=max_bytes)
        except (requests.RequestException, OSError) as exc:
            raise HttpTransportError(
                f"HTTP body read failed for '{current_url}': {exc}"
            ) from exc
        return status, text, resp_headers
    finally:
        if active_session is not None:
            active_session.close()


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
