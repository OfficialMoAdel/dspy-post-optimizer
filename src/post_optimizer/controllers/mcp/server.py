"""
Stateless JSON-RPC 2.0 MCP request dispatcher over Post Optimizer service layer.
Transport framing (STDIO NDJSON/LSP) is isolated in `post_optimizer.transport.mcp_stdio`.
"""

import contextlib
import json
import sys
from typing import Any, BinaryIO, Callable, Dict, List, Optional

from post_optimizer import __version__
from post_optimizer.constants import DEFAULT_WORKSPACE_ID, FACT_VAULT_CATEGORIES
from post_optimizer.controllers.mcp.schemas import (
    MCP_PROTOCOL_VERSION,
    MCP_TOOLS,
    SERVER_NAME,
)
from post_optimizer.service import (
    add_fact_payload,
    add_glossary_entry_payload,
    cascade_repurpose_payload,
    extract_personal_pack_payload,
    generate_campaign_payload,
    generate_post_payload,
    get_fact_vault_payload,
    get_glossary_payload,
    ingest_source_payload,
    list_register_packs_payload,
    list_workspaces_payload,
    validate_post_payload,
)
from post_optimizer.transport.mcp_stdio import StdioTransport

SUPPORTED_PROTOCOL_VERSIONS = frozenset({MCP_PROTOCOL_VERSION})


def _parse_optional_int(value: Any, name: str) -> Optional[int]:
    """Parse an optional integer MCP tool argument, treating blank strings as None."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Parameter '{name}' must be an integer, not a boolean.")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        value = stripped
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be an integer.") from exc


class PostOptimizerMCPServer:
    """Stateless JSON-RPC 2.0 MCP request dispatcher over Post Optimizer service layer."""

    def __init__(
        self,
        tool_handlers: Optional[Dict[str, Callable[[Dict[str, Any]], Any]]] = None,
    ) -> None:
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = {
            "list_workspaces": self._tool_list_workspaces,
            "get_fact_vault": self._tool_get_fact_vault,
            "add_fact": self._tool_add_fact,
            "validate_post": self._tool_validate_post,
            "ingest_content": self._tool_ingest_content,
            "generate_post": self._tool_generate_post,
            "generate_campaign": self._tool_generate_campaign,
            "cascade_repurpose": self._tool_cascade_repurpose,
            "list_register_packs": self._tool_list_register_packs,
            "get_glossary": self._tool_get_glossary,
            "add_glossary_entry": self._tool_add_glossary_entry,
            "extract_personal_pack": self._tool_extract_personal_pack,
        }
        if tool_handlers:
            self._handlers.update(tool_handlers)

    @staticmethod
    def _tool_list_workspaces(args: Dict[str, Any]) -> Any:
        _ = args
        return list_workspaces_payload()

    @staticmethod
    def _tool_get_fact_vault(args: Dict[str, Any]) -> Any:
        return get_fact_vault_payload(
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID)
        )

    @staticmethod
    def _tool_add_fact(args: Dict[str, Any]) -> Any:
        return add_fact_payload(
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID),
            category=str(args.get("category") or FACT_VAULT_CATEGORIES[0]),
            content=str(args.get("content") or ""),
            banned_phrases=args.get("banned_phrases") or [],
        )

    @staticmethod
    def _tool_validate_post(args: Dict[str, Any]) -> Any:
        if "content" not in args:
            raise ValueError("Missing required parameter 'content'.")
        return validate_post_payload(
            content=args["content"],
            platform_id=str(args.get("platform_id") or "x_single"),
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID),
            extra_banned_phrases=args.get("extra_banned_phrases") or [],
            register_pack_id=args.get("register_pack_id"),
            warmth_level=args.get("warmth_level"),
            language=args.get("language"),
        )

    @staticmethod
    def _tool_ingest_content(args: Dict[str, Any]) -> Any:
        return ingest_source_payload(
            url=args.get("url"),
            file_path=args.get("file_path"),
            markdown_text=args.get("markdown_text"),
            filename=str(args.get("filename") or "note.md"),
            save_to_vault=bool(args.get("save_to_vault", False)),
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID),
            enrich_with_ai=bool(args.get("enrich_with_ai", False)),
        )

    @staticmethod
    def _tool_generate_post(args: Dict[str, Any]) -> Any:
        if not args.get("input_text"):
            raise ValueError("Missing required parameter 'input_text'.")
        return generate_post_payload(
            input_text=str(args["input_text"]),
            platform_id=args.get("platform_id"),
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID),
            persona_id=args.get("persona_id"),
            language=args.get("language"),
            arabic_dialect=args.get("arabic_dialect"),
            register_pack_id=args.get("register_pack_id"),
            warmth_level=args.get("warmth_level"),
            strategy=str(args.get("strategy") or "pairwise"),
            voice_strategy=args.get("voice_strategy"),
            polish_draft=bool(args.get("polish_draft", False)),
            target_parts=int(args.get("target_parts") or 5),
            save_run=bool(args.get("save_run", True)),
        )

    @staticmethod
    def _tool_generate_campaign(args: Dict[str, Any]) -> Any:
        if not args.get("source_brief"):
            raise ValueError("Missing required parameter 'source_brief'.")
        return generate_campaign_payload(
            source_brief=str(args["source_brief"]),
            platform_id=args.get("platform_id") or "linkedin_post",
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID),
            angle_ids=args.get("angle_ids"),
            persona_id=args.get("persona_id"),
            language=args.get("language"),
            arabic_dialect=args.get("arabic_dialect"),
            register_pack_id=args.get("register_pack_id"),
            warmth_level=args.get("warmth_level"),
            voice_strategy=args.get("voice_strategy"),
            target_parts=int(args.get("target_parts") or 5),
        )

    @staticmethod
    def _tool_cascade_repurpose(args: Dict[str, Any]) -> Any:
        for req in ("anchor_content", "source_platform_id", "target_platform_ids"):
            if req not in args:
                raise ValueError(f"Missing required parameter '{req}'.")
        raw_targets = args["target_platform_ids"]
        if not isinstance(raw_targets, list) or not raw_targets:
            raise ValueError(
                "'target_platform_ids' must be a non-empty list of platform IDs."
            )
        return cascade_repurpose_payload(
            anchor_content=args["anchor_content"],
            source_platform_id=str(args["source_platform_id"]),
            target_platform_ids=list(raw_targets),
            original_concept=str(args.get("original_concept") or ""),
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID),
            persona_id=args.get("persona_id"),
            language=args.get("language"),
            arabic_dialect=args.get("arabic_dialect"),
            register_pack_id=args.get("register_pack_id"),
            warmth_level=args.get("warmth_level"),
            voice_strategy=args.get("voice_strategy"),
            target_parts=int(args.get("target_parts") or 5),
        )

    @staticmethod
    def _tool_list_register_packs(args: Dict[str, Any]) -> Any:
        _ = args
        return list_register_packs_payload()

    @staticmethod
    def _tool_get_glossary(args: Dict[str, Any]) -> Any:
        return get_glossary_payload(
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID),
            register_pack_id=args.get("register_pack_id"),
            query_text=args.get("query_text"),
        )

    @staticmethod
    def _tool_add_glossary_entry(args: Dict[str, Any]) -> Any:
        if not args.get("source") or not args.get("target"):
            raise ValueError("Missing required parameters 'source' and 'target'.")
        raw_variants = args.get("variants")
        if raw_variants is not None and not isinstance(raw_variants, list):
            raise ValueError("Parameter 'variants' must be a list of strings.")
        raw_kind = args.get("kind")
        clean_kind = str(raw_kind).strip() if raw_kind is not None else ""
        parsed_priority = _parse_optional_int(args.get("priority"), "priority")
        return add_glossary_entry_payload(
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID),
            source=str(args["source"]),
            target=str(args["target"]),
            variants=raw_variants,
            kind=clean_kind or None,
            priority=parsed_priority,
        )

    @staticmethod
    def _tool_extract_personal_pack(args: Dict[str, Any]) -> Any:
        if not args.get("pack_name"):
            raise ValueError("Missing required parameter 'pack_name'.")
        return extract_personal_pack_payload(
            pack_name=str(args["pack_name"]),
            samples=args.get("samples"),
            samples_text=args.get("samples_text"),
            pack_id=args.get("pack_id"),
            default_platform_id=args.get("default_platform_id"),
            use_ai=bool(args.get("use_ai", False)),
            bind_workspace=bool(args.get("bind_workspace", False)),
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID),
        )

    def _list_resources(self) -> List[Dict[str, Any]]:
        ws_payload = list_workspaces_payload()
        resources: List[Dict[str, Any]] = [
            {
                "uri": "post-optimizer://workspaces",
                "name": "Workspaces",
                "description": "All configured Post Optimizer brand workspaces.",
                "mimeType": "application/json",
            },
            {
                "uri": "post-optimizer://register-packs",
                "name": "Register Packs",
                "description": "Available pluggable Arabic Register & Dialect Packs.",
                "mimeType": "application/json",
            },
        ]
        for ws in ws_payload["workspaces"]:
            resources.append(
                {
                    "uri": f"post-optimizer://workspace/{ws['id']}/fact-vault",
                    "name": f"Fact Vault ({ws['name']})",
                    "description": f"Verified brand facts & banned phrases for workspace '{ws['name']}'.",
                    "mimeType": "application/json",
                }
            )
        return resources

    def _read_resource(self, uri: str) -> Dict[str, Any]:
        if uri == "post-optimizer://workspaces":
            data = list_workspaces_payload()
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(data, indent=2, ensure_ascii=False),
                    }
                ]
            }
        if uri == "post-optimizer://register-packs":
            data = list_register_packs_payload()
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(data, indent=2, ensure_ascii=False),
                    }
                ]
            }
        prefix = "post-optimizer://workspace/"
        suffix = "/fact-vault"
        if uri.startswith(prefix) and uri.endswith(suffix):
            ws_id = uri[len(prefix) : -len(suffix)].strip()
            data = get_fact_vault_payload(workspace_id=ws_id)
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(data, indent=2, ensure_ascii=False),
                    }
                ]
            }
        raise ValueError(f"Unknown resource URI: {uri}")

    def handle_request(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process one JSON-RPC 2.0 request dict; returns None for notifications."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": message.get("id") if isinstance(message, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 Request"},
            }

        req_id = message.get("id")
        raw_method = message.get("method")
        if not isinstance(raw_method, str) or not raw_method.strip():
            return {
                "jsonrpc": "2.0",
                "id": req_id if "id" in message else None,
                "error": {
                    "code": -32600,
                    "message": "Invalid Request: 'method' must be a non-empty string.",
                },
            }
        method = raw_method
        raw_params = message.get("params")
        if raw_params is None:
            params: Dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            if "id" not in message:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32602,
                    "message": "Invalid params: expected a JSON object.",
                },
            }

        # Notifications have no 'id' and must NOT emit a response
        if "id" not in message:
            return None

        if method == "initialize":
            client_proto = str(params.get("protocolVersion") or "").strip()
            negotiated_proto = (
                client_proto
                if client_proto in SUPPORTED_PROTOCOL_VERSIONS
                else MCP_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated_proto,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": __version__,
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            raw_tool_args = params.get("arguments")
            tool_args = {} if raw_tool_args is None else raw_tool_args
            if not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [
                            {"type": "text", "text": "Tool arguments must be an object."}
                        ],
                    },
                }
            handler = self._handlers.get(tool_name)
            if handler is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [
                            {"type": "text", "text": f"Unknown tool: '{tool_name}'"}
                        ],
                    },
                }
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    output = handler(tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": False,
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    output, indent=2, ensure_ascii=False
                                ),
                            }
                        ],
                        "structuredContent": output,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                    },
                }

        if method == "resources/list":
            try:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"resources": self._list_resources()},
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": str(exc)},
                }

        if method == "resources/read":
            uri = str(params.get("uri") or "")
            try:
                res = self._read_resource(uri)
                return {"jsonrpc": "2.0", "id": req_id, "result": res}
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def run_stdio_server(
    server: Optional[PostOptimizerMCPServer] = None,
    in_stream: Optional[BinaryIO] = None,
    out_stream: Optional[BinaryIO] = None,
) -> None:
    """Serve MCP JSON-RPC requests over STDIO until EOF."""
    srv = server or PostOptimizerMCPServer()
    transport = StdioTransport(in_stream=in_stream, out_stream=out_stream)
    transport.serve(srv.handle_request)
