"""
Lightweight Pure-Python MCP Server over STDIO (Phase 3 / v11 — zero Streamlit, zero extra SDK).
Implements JSON-RPC 2.0 Model Context Protocol supporting BOTH newline-delimited JSON (NDJSON)
and Content-Length LSP framing so IDEs (Cursor, Windsurf, VS Code, Claude Desktop) and Obsidian
MCP plugins can invoke the decoupled Post Optimizer engine directly.

Invoke via `post-optimizer-mcp` or `python -m post_optimizer.mcp_server`.
"""

import contextlib
import json
import sys
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Tuple

from post_optimizer import __version__
from post_optimizer.constants import (
    DEFAULT_CAMPAIGN_ANGLE_IDS,
    DEFAULT_WORKSPACE_ID,
    FACT_VAULT_CATEGORIES,
    GLOSSARY_KINDS,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.platforms import PLATFORM_PROFILES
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

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "post-optimizer"
MAX_MCP_MESSAGE_BYTES = 10 * 1024 * 1024  # 10 MiB hard frame cap

_PLATFORM_ENUM = list(PLATFORM_PROFILES.keys())
_WARMTH_ENUM = ["auto", *WARMTH_LEVEL_ORDER]

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "list_workspaces",
        "description": "List all isolated brand/client workspaces stored in Post Optimizer SQLite.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_fact_vault",
        "description": "Read verified brand facts, links, pricing, audience, and banned phrases for a workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {
                    "type": "string",
                    "default": DEFAULT_WORKSPACE_ID,
                    "description": "Workspace ID (defaults to 'default').",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "add_fact",
        "description": "Add a verified brand fact and/or banned phrases to a workspace Fact Vault.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string", "default": DEFAULT_WORKSPACE_ID},
                "category": {
                    "type": "string",
                    "enum": FACT_VAULT_CATEGORIES,
                    "default": FACT_VAULT_CATEGORIES[0],
                },
                "content": {
                    "type": "string",
                    "description": "Verified factual statement (features, price, link, DM info, audience).",
                },
                "banned_phrases": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                    "description": "Optional list of strictly banned phrases blocked by PostValidator.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "validate_post",
        "description": "Deterministically validate a draft against platform character/URL/fold limits, Fact Vault banned phrases, and Arabic/English AI-slop clichés ($0 cost).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {
                    "description": "Post text string (or array of strings for multi-part threads/carousels).",
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                },
                "platform_id": {
                    "type": "string",
                    "enum": _PLATFORM_ENUM,
                    "default": "x_single",
                },
                "workspace_id": {"type": "string", "default": DEFAULT_WORKSPACE_ID},
                "register_pack_id": {"type": "string"},
                "warmth_level": {"type": "string", "enum": _WARMTH_ENUM},
                "language": {"type": "string", "enum": ["auto", "en", "ar"]},
                "extra_banned_phrases": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
            },
            "required": ["content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ingest_content",
        "description": "Import a public URL (article/GitHub/YouTube), local file (.md/.txt/.pdf), or Obsidian Markdown text and automatically extract grounded facts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http(s) URL to import."},
                "file_path": {
                    "type": "string",
                    "description": "Local path to Markdown, Obsidian note, or PDF file.",
                },
                "markdown_text": {
                    "type": "string",
                    "description": "Raw Markdown or Obsidian note content passed directly from editor.",
                },
                "filename": {"type": "string", "default": "note.md"},
                "workspace_id": {"type": "string", "default": DEFAULT_WORKSPACE_ID},
                "save_to_vault": {
                    "type": "boolean",
                    "default": False,
                    "description": "Save extracted facts into the workspace Fact Vault.",
                },
                "enrich_with_ai": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_post",
        "description": "Generate and optimize a platform-native social post grounded in Workspace Fact Vault and learned voice.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_text": {"type": "string", "description": "Raw idea, notes, or draft."},
                "platform_id": {
                    "type": "string",
                    "enum": _PLATFORM_ENUM,
                    "default": "x_single",
                },
                "workspace_id": {"type": "string", "default": DEFAULT_WORKSPACE_ID},
                "persona_id": {"type": "string"},
                "language": {"type": "string", "enum": ["auto", "en", "ar"]},
                "arabic_dialect": {"type": "string"},
                "register_pack_id": {"type": "string"},
                "warmth_level": {"type": "string", "enum": _WARMTH_ENUM},
                "strategy": {
                    "type": "string",
                    "enum": ["pairwise", "hill_climbing"],
                    "default": "pairwise",
                },
                "voice_strategy": {
                    "type": "string",
                    "enum": ["dynamic_few_shot", "gepa", "hybrid"],
                },
                "polish_draft": {"type": "boolean", "default": False},
                "target_parts": {"type": "integer", "minimum": 2, "maximum": 10, "default": 5},
                "save_run": {"type": "boolean", "default": True},
            },
            "required": ["input_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_campaign",
        "description": "Generate a 3–5 angle weekly campaign (educational, customer_story, comparison, direct_offer, behind_the_scenes) with Obsidian-ready Markdown export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_brief": {
                    "type": "string",
                    "description": "Product sheet, technical note, or imported brief.",
                },
                "platform_id": {
                    "type": "string",
                    "enum": _PLATFORM_ENUM,
                    "default": "linkedin_post",
                },
                "workspace_id": {"type": "string", "default": DEFAULT_WORKSPACE_ID},
                "angle_ids": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": DEFAULT_CAMPAIGN_ANGLE_IDS,
                    },
                },
                "persona_id": {"type": "string"},
                "language": {"type": "string", "enum": ["auto", "en", "ar"]},
                "arabic_dialect": {"type": "string"},
                "register_pack_id": {"type": "string"},
                "warmth_level": {"type": "string", "enum": _WARMTH_ENUM},
                "target_parts": {"type": "integer", "minimum": 2, "maximum": 10, "default": 5},
            },
            "required": ["source_brief"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cascade_repurpose",
        "description": "Repurpose an approved Anchor post into multiple target platforms concurrently with Fact Vault and PostValidator enforcement.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "anchor_content": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                },
                "source_platform_id": {"type": "string", "enum": _PLATFORM_ENUM},
                "target_platform_ids": {
                    "type": "array",
                    "items": {"type": "string", "enum": _PLATFORM_ENUM},
                    "minItems": 1,
                },
                "original_concept": {"type": "string", "default": ""},
                "workspace_id": {"type": "string", "default": DEFAULT_WORKSPACE_ID},
                "persona_id": {"type": "string"},
                "language": {"type": "string", "enum": ["auto", "en", "ar"]},
                "arabic_dialect": {"type": "string"},
                "register_pack_id": {"type": "string"},
                "warmth_level": {"type": "string", "enum": _WARMTH_ENUM},
                "target_parts": {"type": "integer", "minimum": 2, "maximum": 10, "default": 5},
            },
            "required": ["anchor_content", "source_platform_id", "target_platform_ids"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_register_packs",
        "description": "List all available pluggable Arabic Register & Dialect Packs (e.g. egyptian_tech_builder, egyptian_business_brand, white_arabic_tech, gulf_tech_business, levantine_creator).",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_glossary",
        "description": "Inspect merged Preferred Glossary entries (Register Pack defaults + Workspace overrides) and optional top-5 query matches.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string", "default": DEFAULT_WORKSPACE_ID},
                "register_pack_id": {"type": "string"},
                "query_text": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "add_glossary_entry",
        "description": "Add a Preferred Glossary / code-switching rule with priority and variants for a workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string", "default": DEFAULT_WORKSPACE_ID},
                "source": {"type": "string"},
                "target": {"type": "string"},
                "variants": {"type": "array", "items": {"type": "string"}},
                "kind": {"type": "string", "enum": GLOSSARY_KINDS, "default": "prefer_arabic"},
                "priority": {"type": "integer", "minimum": 1, "maximum": 100, "default": 75},
            },
            "required": ["source", "target"],
            "additionalProperties": False,
        },
    },
    {
        "name": "extract_personal_pack",
        "description": "Extract a Personal Dialect Pack JSON from 3–10 past posts or transcripts and save it into data/register_packs/ (optionally binding it to a workspace).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pack_name": {"type": "string", "description": "Display name for the custom personal voice pack."},
                "samples": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of 3–10 past posts written by the user.",
                },
                "samples_text": {
                    "type": "string",
                    "description": "Alternative raw text containing 3–10 posts separated by '---'.",
                },
                "pack_id": {"type": "string"},
                "default_platform_id": {"type": "string", "enum": _PLATFORM_ENUM},
                "use_ai": {"type": "boolean", "default": False},
                "bind_workspace": {"type": "boolean", "default": False},
                "workspace_id": {"type": "string", "default": DEFAULT_WORKSPACE_ID},
            },
            "required": ["pack_name"],
            "additionalProperties": False,
        },
    },
]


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
            target_parts=int(args.get("target_parts") or 5),
        )

    @staticmethod
    def _tool_cascade_repurpose(args: Dict[str, Any]) -> Any:
        for req in ("anchor_content", "source_platform_id", "target_platform_ids"):
            if req not in args:
                raise ValueError(f"Missing required parameter '{req}'.")
        return cascade_repurpose_payload(
            anchor_content=args["anchor_content"],
            source_platform_id=str(args["source_platform_id"]),
            target_platform_ids=list(args["target_platform_ids"]),
            original_concept=str(args.get("original_concept") or ""),
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID),
            persona_id=args.get("persona_id"),
            language=args.get("language"),
            arabic_dialect=args.get("arabic_dialect"),
            register_pack_id=args.get("register_pack_id"),
            warmth_level=args.get("warmth_level"),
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
        return add_glossary_entry_payload(
            workspace_id=str(args.get("workspace_id") or DEFAULT_WORKSPACE_ID),
            source=str(args["source"]),
            target=str(args["target"]),
            variants=args.get("variants") or [],
            kind=str(args.get("kind") or "prefer_arabic"),
            priority=int(args.get("priority") or 75),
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
        method = str(message.get("method") or "")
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
            client_proto = str(
                params.get("protocolVersion") or MCP_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_proto or MCP_PROTOCOL_VERSION,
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
            tool_args = params.get("arguments") or {}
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
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"resources": self._list_resources()},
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


def _read_exact(stream: BinaryIO, length: int) -> bytes:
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


def _read_mcp_message(stream: BinaryIO) -> Optional[Tuple[bytes, str]]:
    """
    Read one MCP JSON-RPC message from `stream`.
    Returns `(payload_bytes, framing_mode)` where framing_mode is `'ndjson'` or `'lsp'`,
    or `None` on EOF. Raises `ValueError` on malformed or oversized LSP headers.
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
            if length < 0 or length > MAX_MCP_MESSAGE_BYTES:
                raise ValueError(
                    f"Content-Length {length} out of bounds (0..{MAX_MCP_MESSAGE_BYTES})."
                )
            body = _read_exact(stream, length)
            if len(body) < length:
                raise ValueError(
                    f"Truncated LSP message body (expected {length} bytes, got {len(body)})."
                )
            return body, "lsp"

        # Newline-delimited JSON framing (MCP 2024-11-05+ standard)
        if len(stripped) > MAX_MCP_MESSAGE_BYTES:
            raise ValueError(
                f"NDJSON message exceeds maximum allowed size ({MAX_MCP_MESSAGE_BYTES} bytes)."
            )
        return stripped, "ndjson"


def _write_mcp_message(
    stream: BinaryIO,
    payload: Dict[str, Any],
    framing: str = "ndjson",
) -> None:
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if framing == "lsp":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def run_stdio_server(
    server: Optional[PostOptimizerMCPServer] = None,
    in_stream: Optional[BinaryIO] = None,
    out_stream: Optional[BinaryIO] = None,
) -> None:
    """Serve MCP JSON-RPC requests over STDIO until EOF."""
    srv = server or PostOptimizerMCPServer()
    reader = in_stream or sys.stdin.buffer
    writer = out_stream or sys.stdout.buffer

    while True:
        try:
            item = _read_mcp_message(reader)
        except ValueError as exc:
            _write_mcp_message(
                writer,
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
            _write_mcp_message(
                writer,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                },
                framing=framing,
            )
            continue

        response = srv.handle_request(message)
        if response is not None:
            _write_mcp_message(writer, response, framing=framing)


def main() -> int:
    run_stdio_server()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
