"""Model Context Protocol (MCP) JSON-RPC 2.0 controller package."""

from post_optimizer.controllers.mcp.schemas import (
    MCP_PROTOCOL_VERSION,
    MCP_TOOLS,
    SERVER_NAME,
)
from post_optimizer.controllers.mcp.server import (
    PostOptimizerMCPServer,
    run_stdio_server,
)

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "MCP_TOOLS",
    "PostOptimizerMCPServer",
    "SERVER_NAME",
    "run_stdio_server",
]
