"""ArgumentParser builder for the Post Optimizer CLI."""

import argparse
from typing import Callable, Collection, Mapping, Optional

from post_optimizer import __version__
from post_optimizer.constants import (
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_CAMPAIGN_ANGLE_IDS,
    DEFAULT_PERSONA_ID,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_WORKSPACE_ID,
    FACT_VAULT_CATEGORIES,
    GLOSSARY_KINDS,
    MAX_THREAD_LENGTH,
    MIN_THREAD_LENGTH,
    VOICE_STRATEGIES,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.controllers.cli.commands import (
    cmd_campaign,
    cmd_cascade,
    cmd_doctor,
    cmd_export,
    cmd_facts,
    cmd_generate,
    cmd_glossary,
    cmd_ingest,
    cmd_mcp,
    cmd_packs,
    cmd_validate,
    cmd_workspaces,
)
from post_optimizer.platforms import PLATFORM_PROFILES

CommandHandler = Callable[[argparse.Namespace], int]
_VOICE_STRATEGY_CHOICES = tuple(VOICE_STRATEGIES.values())


def _bounded_parts(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer for --parts: {value!r}") from exc
    if parsed < MIN_THREAD_LENGTH or parsed > MAX_THREAD_LENGTH:
        raise argparse.ArgumentTypeError(
            f"--parts must be between {MIN_THREAD_LENGTH} and {MAX_THREAD_LENGTH} (got {parsed})."
        )
    return parsed


def _bounded_priority(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid integer for --priority: {value!r}"
        ) from exc
    if parsed < 1 or parsed > 100:
        raise argparse.ArgumentTypeError(
            f"--priority must be between 1 and 100 (got {parsed})."
        )
    return parsed


def _make_csv_validator(
    allowed: Collection[str], label: str
) -> Callable[[str], str]:
    allowed_set = set(allowed)
    allowed_display = ", ".join(sorted(allowed_set))

    def _validate(value: str) -> str:
        items = [part.strip() for part in value.split(",") if part.strip()]
        if not items:
            raise argparse.ArgumentTypeError(
                f"{label} must contain at least one valid ID ({allowed_display})."
            )
        unknown = [item for item in items if item not in allowed_set]
        if unknown:
            raise argparse.ArgumentTypeError(
                f"Unknown {label} ID(s): {', '.join(unknown)}. Valid: {allowed_display}."
            )
        deduped = list(dict.fromkeys(items))
        return ",".join(deduped)

    return _validate


_validate_platforms_csv = _make_csv_validator(PLATFORM_PROFILES.keys(), "platform")
_validate_angles_csv = _make_csv_validator(DEFAULT_CAMPAIGN_ANGLE_IDS, "angle")


def build_parser(
    handlers: Optional[Mapping[str, CommandHandler]] = None,
) -> argparse.ArgumentParser:
    """Build the top-level CLI `ArgumentParser` wired to `handlers` (or defaults)."""
    h = dict(handlers or {})

    parser = argparse.ArgumentParser(
        prog="post-optimizer",
        description="Headless CLI for DSPy Social Content Optimizer (Workspaces, Fact Vault, Ingest, Generate, Campaign, Cascade, MCP).",
    )
    parser.add_argument(
        "--version", action="version", version=f"post-optimizer {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # workspaces
    ws_p = sub.add_parser("workspaces", help="List or create isolated brand workspaces")
    ws_sub = ws_p.add_subparsers(dest="ws_action", required=True)
    ws_list = ws_sub.add_parser("list", help="List workspaces")
    ws_list.add_argument("--json", action="store_true", help="Output JSON")
    ws_create = ws_sub.add_parser("create", help="Create a new workspace")
    ws_create.add_argument("name", help="Workspace display name")
    ws_create.add_argument(
        "--platforms",
        default=None,
        type=_validate_platforms_csv,
        help=f"Comma-separated platform IDs ({', '.join(PLATFORM_PROFILES.keys())})",
    )
    ws_create.add_argument("--persona", default=DEFAULT_PERSONA_ID)
    ws_create.add_argument("--dialect", default=DEFAULT_ARABIC_DIALECT)
    ws_create.add_argument(
        "--pack",
        default=DEFAULT_REGISTER_PACK_ID,
        help="Default Register Pack ID (e.g. egyptian_tech_builder, egyptian_business_brand)",
    )
    ws_create.add_argument("--json", action="store_true")
    ws_p.set_defaults(func=h.get("workspaces", cmd_workspaces))

    # packs
    pk_p = sub.add_parser("packs", help="Inspect or extract Register & Dialect Packs")
    pk_sub = pk_p.add_subparsers(dest="packs_action", required=True)
    pk_list = pk_sub.add_parser("list", help="List available Register Packs")
    pk_list.add_argument("--json", action="store_true")
    pk_ext = pk_sub.add_parser(
        "extract",
        help="Extract a Personal Dialect Pack from 3–10 past posts (separated by ---)",
    )
    pk_ext.add_argument("--name", required=True, help="Display name for your Personal Dialect Pack")
    pk_ext.add_argument("--pack-id", default=None, help="Optional custom pack ID (slug)")
    pk_ext_src = pk_ext.add_mutually_exclusive_group(required=False)
    pk_ext_src.add_argument("--text", default=None, help="Past posts separated by ---")
    pk_ext_src.add_argument(
        "--file", default=None, help="Local .txt/.md file containing 3–10 past posts"
    )
    pk_ext.add_argument("--platform", default=None, choices=list(PLATFORM_PROFILES.keys()))
    pk_ext.add_argument("--ai", action="store_true", help="Enrich extracted rules & glossary with LLM")
    pk_ext.add_argument(
        "--bind-workspace",
        action="store_true",
        help="Set the newly extracted pack as default for --workspace",
    )
    pk_ext.add_argument("--workspace", default=DEFAULT_WORKSPACE_ID)
    pk_ext.add_argument("--model", default=None)
    pk_ext.add_argument("--adapter", default=None)
    pk_ext.add_argument("--json", action="store_true")
    pk_del = pk_sub.add_parser("delete", help="Delete a custom Register Pack by ID")
    pk_del.add_argument("pack_id", help="Custom Register Pack ID to delete")
    pk_del.add_argument("--json", action="store_true")
    pk_p.set_defaults(func=h.get("packs", cmd_packs))

    # glossary
    gl_p = sub.add_parser(
        "glossary", help="Manage workspace Preferred Glossary & code-switching terms"
    )
    gl_sub = gl_p.add_subparsers(dest="glossary_action", required=True)
    gl_list = gl_sub.add_parser("list", help="List or test-match glossary entries")
    gl_list.add_argument("--workspace", default=DEFAULT_WORKSPACE_ID)
    gl_list.add_argument("--pack", default=None, help="Optional Register Pack ID to merge")
    gl_list.add_argument(
        "--match",
        default=None,
        help="Optional sample query text to inspect top-5 conditional matches",
    )
    gl_list.add_argument("--json", action="store_true")
    gl_add = gl_sub.add_parser("add", help="Add a workspace Preferred Glossary entry")
    gl_add.add_argument("--workspace", default=DEFAULT_WORKSPACE_ID)
    gl_add.add_argument("--source", required=True, help="Source term or phrase")
    gl_add.add_argument("--target", required=True, help="Preferred output term")
    gl_add.add_argument("--variants", default=None, help="Comma-separated variants")
    gl_add.add_argument(
        "--kind",
        default=None,
        choices=GLOSSARY_KINDS,
        help="Rule kind (defaults to existing kind on update, or 'prefer_arabic' on insert)",
    )
    gl_add.add_argument(
        "--priority",
        type=_bounded_priority,
        default=None,
        metavar="1-100",
        help="Priority 1-100 (defaults to existing priority on update, or 75 on insert)",
    )
    gl_add.add_argument("--json", action="store_true")
    gl_p.set_defaults(func=h.get("glossary", cmd_glossary))

    # facts
    f_p = sub.add_parser("facts", help="Manage workspace Fact Vault entries")
    f_sub = f_p.add_subparsers(dest="facts_action", required=True)
    f_list = f_sub.add_parser("list", help="List Fact Vault entries")
    f_list.add_argument("--workspace", default=DEFAULT_WORKSPACE_ID)
    f_list.add_argument("--json", action="store_true")
    f_add = f_sub.add_parser("add", help="Add a Fact Vault entry or banned phrases")
    f_add.add_argument("--workspace", default=DEFAULT_WORKSPACE_ID)
    f_add.add_argument(
        "--category",
        default=FACT_VAULT_CATEGORIES[0],
        choices=FACT_VAULT_CATEGORIES,
    )
    f_add.add_argument("--content", default="")
    f_add.add_argument("--banned", default="", help="Comma-separated banned phrases")
    f_add.add_argument("--json", action="store_true")
    f_p.set_defaults(func=h.get("facts", cmd_facts))

    # doctor
    doc_p = sub.add_parser(
        "doctor",
        help="Check Python, DSPy, SQLite WAL, Register Packs, API key, DNS/HTTPS, and optional live call",
    )
    doc_p.add_argument("--live", action="store_true", help="Run a real minimal LLM ping call")
    doc_p.add_argument("--no-network", action="store_true", help="Skip DNS/HTTPS check")
    doc_p.add_argument("--model", default=None)
    doc_p.add_argument("--adapter", default=None)
    doc_p.add_argument("--json", action="store_true", help="Print structured JSON to stdout")
    doc_p.set_defaults(func=h.get("doctor", cmd_doctor))

    # validate
    v_p = sub.add_parser(
        "validate",
        help="Validate a post against platform limits, Fact Vault banned phrases, Drift Gate, and AI-slop",
    )
    v_p.add_argument("--platform", default="x_single", choices=list(PLATFORM_PROFILES.keys()))
    v_p.add_argument("--workspace", default=DEFAULT_WORKSPACE_ID)
    v_p.add_argument("--pack", default=None, help="Register Pack ID (or 'off')")
    v_p.add_argument(
        "--warmth",
        default=None,
        choices=["auto", *WARMTH_LEVEL_ORDER],
        help="Optional Warmth / Register Dial override for Drift Gate validation",
    )
    v_p.add_argument("--language", default=None, choices=["auto", "en", "ar"])
    v_src = v_p.add_mutually_exclusive_group(required=False)
    v_src.add_argument("--text", default=None)
    v_src.add_argument("--file", default=None)
    v_p.add_argument("--banned", default="", help="Extra comma-separated banned phrases")
    v_p.add_argument("--json", action="store_true")
    v_p.set_defaults(func=h.get("validate", cmd_validate))

    # ingest
    i_p = sub.add_parser(
        "ingest",
        help="Import content from a URL (article/GitHub/YouTube) or file (.md/.txt/.pdf)",
    )
    i_src = i_p.add_mutually_exclusive_group(required=True)
    i_src.add_argument("--url", default=None, help="Public URL to import")
    i_src.add_argument("--file", default=None, help="Local Markdown/Obsidian/PDF file")
    i_p.add_argument("--workspace", default=DEFAULT_WORKSPACE_ID)
    i_p.add_argument(
        "--save-vault",
        action="store_true",
        help="Persist extracted facts to workspace Fact Vault",
    )
    i_p.add_argument("--ai", action="store_true", help="Refine extracted facts with LLM")
    i_p.add_argument("--model", default=None)
    i_p.add_argument("--adapter", default=None)
    i_p.add_argument("--json", action="store_true")
    i_p.set_defaults(func=h.get("ingest", cmd_ingest))

    # generate
    g_p = sub.add_parser("generate", help="Generate/optimize a platform-native social post")
    g_src = g_p.add_mutually_exclusive_group(required=False)
    g_src.add_argument("--text", default=None, help="Raw idea or draft text")
    g_src.add_argument("--file", default=None, help="Local Markdown/Obsidian/PDF file")
    g_src.add_argument("--url", default=None, help="Public URL to ingest and draft from")
    g_p.add_argument("--platform", default=None, choices=list(PLATFORM_PROFILES.keys()))
    g_p.add_argument("--workspace", default=DEFAULT_WORKSPACE_ID)
    g_p.add_argument("--persona", default=None)
    g_p.add_argument("--language", default=None, choices=["auto", "en", "ar"])
    g_p.add_argument("--dialect", default=None)
    g_p.add_argument("--pack", default=None, help="Register Pack ID (or 'off')")
    g_p.add_argument(
        "--warmth",
        default=None,
        choices=["auto", *WARMTH_LEVEL_ORDER],
        help="Warmth / Register Dial level (formal_calm, white_arabic, educated_egyptian, warm_brand, or auto)",
    )
    g_p.add_argument(
        "--strategy",
        default="pairwise",
        choices=["pairwise", "hill_climbing"],
    )
    g_p.add_argument(
        "--voice-strategy",
        default=None,
        choices=_VOICE_STRATEGY_CHOICES,
    )
    g_p.add_argument("--polish-draft", action="store_true")
    g_p.add_argument("--parts", type=_bounded_parts, default=5)
    g_p.add_argument("--model", default=None)
    g_p.add_argument("--evaluator-model", default=None)
    g_p.add_argument("--adapter", default=None)
    g_p.add_argument("--no-save", action="store_true", help="Do not persist run to SQLite")
    g_p.add_argument(
        "--show-examples",
        action="store_true",
        help="Print TF-IDF retrieved examples to stderr",
    )
    g_p.add_argument(
        "--debug-prompt",
        action="store_true",
        help="Print Register Pack, shift, glossary, Fact Vault & prompt context to stderr",
    )
    g_p.add_argument("--json", action="store_true")
    g_p.set_defaults(func=h.get("generate", cmd_generate))

    # campaign
    c_p = sub.add_parser(
        "campaign", help="Generate a 3-5 angle weekly campaign from one brief or file"
    )
    c_src = c_p.add_mutually_exclusive_group(required=False)
    c_src.add_argument("--text", default=None)
    c_src.add_argument("--file", default=None)
    c_src.add_argument("--url", default=None)
    c_p.add_argument("--platform", default="linkedin_post", choices=list(PLATFORM_PROFILES.keys()))
    c_p.add_argument("--workspace", default=DEFAULT_WORKSPACE_ID)
    c_p.add_argument(
        "--angles",
        default=None,
        type=_validate_angles_csv,
        help="Comma-separated angle IDs (educational,customer_story,comparison,direct_offer,behind_the_scenes)",
    )
    c_p.add_argument("--persona", default=None)
    c_p.add_argument("--language", default=None, choices=["auto", "en", "ar"])
    c_p.add_argument("--dialect", default=None)
    c_p.add_argument("--pack", default=None, help="Register Pack ID (or 'off')")
    c_p.add_argument(
        "--warmth",
        default=None,
        choices=["auto", *WARMTH_LEVEL_ORDER],
        help="Warmth / Register Dial level (formal_calm, white_arabic, educated_egyptian, warm_brand, or auto)",
    )
    c_p.add_argument(
        "--voice-strategy",
        default=None,
        choices=_VOICE_STRATEGY_CHOICES,
    )
    c_p.add_argument("--parts", type=_bounded_parts, default=5)
    c_p.add_argument("--model", default=None)
    c_p.add_argument("--adapter", default=None)
    c_p.add_argument("--format", default="md", choices=["md", "json"])
    c_p.add_argument("--out", default=None, help="Write campaign output to file path")
    c_p.add_argument(
        "--show-examples",
        action="store_true",
        help="Print TF-IDF retrieved examples to stderr",
    )
    c_p.add_argument(
        "--debug-prompt",
        action="store_true",
        help="Print Register Pack, shift, glossary, Fact Vault & prompt context to stderr",
    )
    c_p.set_defaults(func=h.get("campaign", cmd_campaign))

    # cascade
    cas_p = sub.add_parser(
        "cascade", help="Repurpose an approved Anchor post across target platforms"
    )
    cas_p.add_argument(
        "--source-platform",
        required=True,
        choices=list(PLATFORM_PROFILES.keys()),
    )
    cas_p.add_argument(
        "--targets",
        required=True,
        type=_validate_platforms_csv,
        help="Comma-separated target platform IDs (e.g. linkedin_post,instagram_post)",
    )
    cas_src = cas_p.add_mutually_exclusive_group(required=False)
    cas_src.add_argument("--text", default=None)
    cas_src.add_argument("--file", default=None)
    cas_p.add_argument("--concept", default="")
    cas_p.add_argument("--workspace", default=DEFAULT_WORKSPACE_ID)
    cas_p.add_argument("--persona", default=None)
    cas_p.add_argument("--language", default=None, choices=["auto", "en", "ar"])
    cas_p.add_argument("--dialect", default=None)
    cas_p.add_argument("--pack", default=None, help="Register Pack ID (or 'off')")
    cas_p.add_argument(
        "--warmth",
        default=None,
        choices=["auto", *WARMTH_LEVEL_ORDER],
        help="Warmth / Register Dial level (formal_calm, white_arabic, educated_egyptian, warm_brand, or auto)",
    )
    cas_p.add_argument(
        "--voice-strategy",
        default=None,
        choices=_VOICE_STRATEGY_CHOICES,
    )
    cas_p.add_argument("--parts", type=_bounded_parts, default=5)
    cas_p.add_argument("--model", default=None)
    cas_p.add_argument("--adapter", default=None)
    cas_p.add_argument(
        "--show-examples",
        action="store_true",
        help="Print retrieved examples to stderr",
    )
    cas_p.add_argument(
        "--debug-prompt",
        action="store_true",
        help="Print Register Pack, shift, glossary, Fact Vault & prompt contexts to stderr",
    )
    cas_p.add_argument("--json", action="store_true")
    cas_p.set_defaults(func=h.get("cascade", cmd_cascade))

    # export
    ex_p = sub.add_parser("export", help="Export the entire SQLite database as JSON")
    ex_p.add_argument("--out", default=None, help="Destination JSON file path")
    ex_p.set_defaults(func=h.get("export", cmd_export))

    # mcp
    m_p = sub.add_parser("mcp", help="Run the STDIO MCP server for IDEs / Obsidian")
    m_p.set_defaults(func=h.get("mcp", cmd_mcp))

    unknown_handlers = sorted(set(h) - set(sub.choices))
    if unknown_handlers:
        raise ValueError(f"Unknown CLI handler(s): {', '.join(unknown_handlers)}")

    return parser
