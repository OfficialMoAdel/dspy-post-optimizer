"""
Lightweight Pure-Python MCP Server entrypoint & backwards-compatible facade (zero Streamlit).
Delegates JSON-RPC dispatch to `post_optimizer.controllers.mcp` and STDIO framing to
`post_optimizer.transport.mcp_stdio`.

Invoke via `post-optimizer-mcp` or `python -m post_optimizer.mcp_server`.
"""

from post_optimizer.controllers.mcp.schemas import (
    MCP_PROTOCOL_VERSION,
    MCP_TOOLS,
    SERVER_NAME,
)
from post_optimizer.controllers.mcp.server import (
    PostOptimizerMCPServer,
    run_stdio_server,
)
from post_optimizer.transport.mcp_stdio import (
    MAX_MCP_MESSAGE_BYTES,
    StdioTransport,
)
from post_optimizer.transport.mcp_stdio import read_exact as _read_exact
from post_optimizer.transport.mcp_stdio import read_mcp_message as _read_mcp_message
from post_optimizer.transport.mcp_stdio import write_mcp_message as _write_mcp_message


def main() -> int:
    run_stdio_server()
    return 0


__all__ = [
    "MAX_MCP_MESSAGE_BYTES",
    "MCP_PROTOCOL_VERSION",
    "MCP_TOOLS",
    "PostOptimizerMCPServer",
    "SERVER_NAME",
    "StdioTransport",
    "_read_exact",
    "_read_mcp_message",
    "_write_mcp_message",
    "main",
    "run_stdio_server",
]


if __name__ == "__main__":
    raise SystemExit(main())
