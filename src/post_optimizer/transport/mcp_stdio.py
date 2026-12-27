"""
MCP STDIO transport mechanics (NDJSON + Content-Length LSP framing, zero business logic).
Handles bounded frame reading, partial pipe reassembly, JSON decoding errors (-32700),
and response framing parity.
"""

import json
import sys
from typing import Any, BinaryIO, Callable, Dict, Optional, Tuple

MAX_MCP_MESSAGE_BYTES = 10 * 1024 * 1024  # 10 MiB hard frame cap


def read_exact(stream: BinaryIO, length: int) -> bytes:
    """Read exactly `length` bytes from `stream`, looping cleanly across partial pipe reads."""
    chunks = bytearray()
    remaining = length
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.extend(chunk)
        remaining -= len(chunk)
    return bytes(chunks)


def read_mcp_message(
    stream: BinaryIO,
    *,
    max_bytes: int = MAX_MCP_MESSAGE_BYTES,
) -> Optional[Tuple[bytes, str]]:
    """
    Read one MCP JSON-RPC message from `stream`.
    Returns `(payload_bytes, framing_mode)` where framing_mode is `'ndjson'` or `'lsp'`,
    or `None` on EOF. Raises `ValueError` on malformed or oversized headers/frames.
    """
    while True:
        first_line = stream.readline()
        if not first_line:
            return None
        stripped = first_line.strip()
        if not stripped:
            continue

        # Content-Length LSP framing
        if stripped.lower().startswith(b"content-length:"):
            headers = {b"content-length": stripped.split(b":", 1)[1].strip()}
            while True:
                hdr_line = stream.readline()
                if not hdr_line or hdr_line in (b"\r\n", b"\n"):
                    break
                if b":" in hdr_line:
                    k, v = hdr_line.split(b":", 1)
                    headers[k.strip().lower()] = v.strip()
            raw_len = headers[b"content-length"]
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError(f"Invalid Content-Length header: {raw_len!r}") from exc
            if length < 0 or length > max_bytes:
                raise ValueError(
                    f"Content-Length {length} out of bounds (0..{max_bytes})."
                )
            body = read_exact(stream, length)
            if len(body) < length:
                raise ValueError(
                    f"Truncated LSP message body (expected {length} bytes, got {len(body)})."
                )
            return body, "lsp"

        # Newline-delimited JSON framing (MCP 2024-11-05+ standard)
        if len(stripped) > max_bytes:
            raise ValueError(
                f"NDJSON message exceeds maximum allowed size ({max_bytes} bytes)."
            )
        return stripped, "ndjson"


def write_mcp_message(
    stream: BinaryIO,
    payload: Dict[str, Any],
    framing: str = "ndjson",
) -> None:
    """Serialize and flush one JSON-RPC response in NDJSON or Content-Length LSP framing."""
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if framing == "lsp":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


class StdioTransport:
    """Framing-aware JSON-RPC 2.0 STDIO transport loop."""

    def __init__(
        self,
        in_stream: Optional[BinaryIO] = None,
        out_stream: Optional[BinaryIO] = None,
        *,
        max_bytes: int = MAX_MCP_MESSAGE_BYTES,
    ) -> None:
        self._reader = in_stream or sys.stdin.buffer
        self._writer = out_stream or sys.stdout.buffer
        self._max_bytes = max_bytes

    def serve(
        self,
        handle_message: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]],
    ) -> None:
        """Read framed JSON-RPC messages until EOF, dispatch via `handle_message`, and write replies."""
        while True:
            try:
                item = read_mcp_message(self._reader, max_bytes=self._max_bytes)
            except ValueError as exc:
                write_mcp_message(
                    self._writer,
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    },
                    framing="lsp",
                )
                continue
            if item is None:
                break
            raw_bytes, framing = item
            try:
                message = json.loads(raw_bytes.decode("utf-8"))
            except Exception as exc:
                write_mcp_message(
                    self._writer,
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    },
                    framing=framing,
                )
                continue

            response = handle_message(message)
            if response is not None:
                write_mcp_message(self._writer, response, framing=framing)
