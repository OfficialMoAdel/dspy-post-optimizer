"""Network transport mechanics (SSRF-safe HTTP fetching, MCP STDIO framing)."""

from post_optimizer.transport.http_client import (
    USER_AGENT,
    HttpFetcher,
    HttpTransportError,
    RequestsHttpFetcher,
    read_bounded_response_text,
    safe_http_get,
    validate_public_url,
)
from post_optimizer.transport.mcp_stdio import (
    MAX_MCP_MESSAGE_BYTES,
    StdioTransport,
    read_exact,
    read_mcp_message,
    write_mcp_message,
)

__all__ = [
    "MAX_MCP_MESSAGE_BYTES",
    "USER_AGENT",
    "HttpFetcher",
    "HttpTransportError",
    "RequestsHttpFetcher",
    "StdioTransport",
    "read_bounded_response_text",
    "read_exact",
    "read_mcp_message",
    "safe_http_get",
    "validate_public_url",
    "write_mcp_message",
]
