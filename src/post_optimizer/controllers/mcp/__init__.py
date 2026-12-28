"""Model Context Protocol (MCP) JSON-RPC 2.0 controller package (lazy server exports)."""

from typing import Any, List

from post_optimizer.controllers.mcp.schemas import (
    MCP_PROTOCOL_VERSION,
    MCP_TOOLS,
    SERVER_NAME,
)

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "MCP_TOOLS",
    "PostOptimizerMCPServer",
    "SERVER_NAME",
    "run_stdio_server",
]


def __getattr__(name: str) -> Any:
    if name in ("PostOptimizerMCPServer", "run_stdio_server"):
        from post_optimizer.controllers.mcp import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
