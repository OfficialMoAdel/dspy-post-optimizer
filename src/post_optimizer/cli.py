"""
Lightweight Headless CLI entrypoint & backwards-compatible facade (zero Streamlit).
Delegates parser definition, formatting, and command execution to `post_optimizer.controllers.cli`
while preserving module-level monkeypatch seams (`generate_post_payload`,
`cascade_repurpose_payload`, `ingest_source_payload`, etc.) for tests.

Invoke via `post-optimizer <command>` or `python -m post_optimizer.cli <command>`.
"""

import argparse
import sys
from typing import Optional, Sequence

from post_optimizer.constants import DEFAULT_WORKSPACE_ID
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
    resolve_input_text,
)
from post_optimizer.controllers.cli.formatting import (
    configure_utf8_streams as _configure_utf8_streams,
)
from post_optimizer.controllers.cli.formatting import (
    emit_debug_output as _emit_debug_output,
)
from post_optimizer.controllers.cli.formatting import print_json as _print_json
from post_optimizer.controllers.cli.parser import build_parser as _build_parser
from post_optimizer.service import (
    add_fact_payload,
    add_glossary_entry_payload,
    cascade_repurpose_payload,
    create_workspace_payload,
    delete_custom_pack_payload,
    doctor_payload,
    export_all_payload,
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


def _resolve_input_text(
    text: Optional[str] = None,
    file_path: Optional[str] = None,
    url: Optional[str] = None,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> str:
    return resolve_input_text(
        text=text,
        file_path=file_path,
        url=url,
        workspace_id=workspace_id,
        ingest_fn=ingest_source_payload,
    )


def _cmd_workspaces(args: argparse.Namespace) -> int:
    return cmd_workspaces(
        args,
        list_workspaces_fn=list_workspaces_payload,
        create_workspace_fn=create_workspace_payload,
    )


def _cmd_packs(args: argparse.Namespace) -> int:
    return cmd_packs(
        args,
        list_packs_fn=list_register_packs_payload,
        extract_pack_fn=extract_personal_pack_payload,
        delete_pack_fn=delete_custom_pack_payload,
    )


def _cmd_glossary(args: argparse.Namespace) -> int:
    return cmd_glossary(
        args,
        get_glossary_fn=get_glossary_payload,
        add_glossary_fn=add_glossary_entry_payload,
    )


def _cmd_facts(args: argparse.Namespace) -> int:
    return cmd_facts(
        args,
        get_facts_fn=get_fact_vault_payload,
        add_fact_fn=add_fact_payload,
    )


def _cmd_doctor(args: argparse.Namespace) -> int:
    return cmd_doctor(args, doctor_fn=doctor_payload)


def _cmd_validate(args: argparse.Namespace) -> int:
    return cmd_validate(args, validate_fn=validate_post_payload)


def _cmd_ingest(args: argparse.Namespace) -> int:
    return cmd_ingest(args, ingest_fn=ingest_source_payload)


def _cmd_generate(args: argparse.Namespace) -> int:
    return cmd_generate(
        args,
        generate_fn=generate_post_payload,
        ingest_fn=ingest_source_payload,
    )


def _cmd_campaign(args: argparse.Namespace) -> int:
    return cmd_campaign(
        args,
        campaign_fn=generate_campaign_payload,
        ingest_fn=ingest_source_payload,
    )


def _cmd_cascade(args: argparse.Namespace) -> int:
    return cmd_cascade(args, cascade_fn=cascade_repurpose_payload)


def _cmd_export(args: argparse.Namespace) -> int:
    return cmd_export(args, export_fn=export_all_payload)


def _cmd_mcp(args: argparse.Namespace) -> int:
    return cmd_mcp(args)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI `ArgumentParser` wired through `cli.py` wrapper handlers."""
    return _build_parser(
        handlers={
            "workspaces": _cmd_workspaces,
            "packs": _cmd_packs,
            "glossary": _cmd_glossary,
            "facts": _cmd_facts,
            "doctor": _cmd_doctor,
            "validate": _cmd_validate,
            "ingest": _cmd_ingest,
            "generate": _cmd_generate,
            "campaign": _cmd_campaign,
            "cascade": _cmd_cascade,
            "export": _cmd_export,
            "mcp": _cmd_mcp,
        }
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "_emit_debug_output",
    "_print_json",
    "_resolve_input_text",
    "build_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
