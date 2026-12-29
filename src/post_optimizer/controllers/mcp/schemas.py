"""MCP server protocol constants and JSON Schema definitions for exposed tools."""

from typing import Any, Dict, List

from post_optimizer.constants import (
    DEFAULT_CAMPAIGN_ANGLE_IDS,
    DEFAULT_WORKSPACE_ID,
    FACT_VAULT_CATEGORIES,
    GLOSSARY_KINDS,
    VOICE_STRATEGIES,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.platforms import PLATFORM_PROFILES

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "post-optimizer"

_PLATFORM_ENUM = list(PLATFORM_PROFILES.keys())
_WARMTH_ENUM = ["auto", *WARMTH_LEVEL_ORDER]

_VOICE_STRATEGY_ENUM = list(VOICE_STRATEGIES.values())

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
                    "enum": list(FACT_VAULT_CATEGORIES),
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
                    "enum": list(_PLATFORM_ENUM),
                    "description": "Platform ID (defaults to active workspace or settings platform).",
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
                    "enum": list(_VOICE_STRATEGY_ENUM),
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
                        "enum": list(DEFAULT_CAMPAIGN_ANGLE_IDS),
                    },
                },
                "persona_id": {"type": "string"},
                "language": {"type": "string", "enum": ["auto", "en", "ar"]},
                "arabic_dialect": {"type": "string"},
                "register_pack_id": {"type": "string"},
                "warmth_level": {"type": "string", "enum": _WARMTH_ENUM},
                "voice_strategy": {
                    "type": "string",
                    "enum": list(_VOICE_STRATEGY_ENUM),
                },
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
                "voice_strategy": {
                    "type": "string",
                    "enum": list(_VOICE_STRATEGY_ENUM),
                },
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
                "kind": {
                    "type": "string",
                    "enum": list(GLOSSARY_KINDS),
                    "default": "prefer_arabic",
                    "description": "Rule kind (omit to preserve existing kind on update, or default to 'prefer_arabic' on insert).",
                },
                "priority": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 75,
                    "description": "Priority 1-100 (omit to preserve existing priority on update, or default to 75 on insert).",
                },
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
