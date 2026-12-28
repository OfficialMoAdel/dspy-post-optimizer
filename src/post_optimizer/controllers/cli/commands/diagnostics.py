"""CLI command handlers for diagnostics, validation, database export, and MCP STDIO server."""

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

from post_optimizer.controllers.cli.formatting import print_json
from post_optimizer.service import (
    doctor_payload,
    export_all_payload,
    validate_post_payload,
)
from post_optimizer.shared.text import parse_banned_phrases_text


def cmd_doctor(
    args: argparse.Namespace,
    *,
    doctor_fn: Callable[..., Any] = doctor_payload,
) -> int:
    payload = doctor_fn(
        live_check=bool(args.live),
        model=args.model,
        adapter_key=args.adapter,
        check_network=not bool(args.no_network),
    )
    checks = payload.get("checks") or {}
    overall = "OK" if payload.get("healthy") else "FAILED"
    print(f"[doctor] Overall status: {overall}", file=sys.stderr)
    rt = checks.get("runtime") or {}
    print(
        f"  - runtime: {'OK' if rt.get('ok') else 'FAIL'} "
        f"(python={rt.get('python_version')}, dspy={rt.get('dspy_version')})",
        file=sys.stderr,
    )
    db_info = checks.get("database") or {}
    if db_info.get("ok"):
        print(
            f"  - database: OK (mode={db_info.get('journal_mode')}, "
            f"schema=v{db_info.get('schema_version')}, "
            f"workspaces={db_info.get('workspaces_count')}, "
            f"glossary={db_info.get('glossary_count')}, "
            f"runs={db_info.get('runs_count')})",
            file=sys.stderr,
        )
    else:
        print(
            f"  - database: FAIL ({db_info.get('error') or db_info.get('journal_mode')})",
            file=sys.stderr,
        )
    pk = checks.get("register_packs") or {}
    print(
        f"  - register_packs: {'OK' if pk.get('ok') else 'FAIL'} "
        f"({pk.get('count', 0)} loaded: {', '.join(pk.get('pack_ids') or [])})",
        file=sys.stderr,
    )
    ak = checks.get("api_key") or {}
    print(
        f"  - api_key: {'OK' if ak.get('ok') else 'MISSING'} "
        f"(source={ak.get('source')}, fp={ak.get('fingerprint')})",
        file=sys.stderr,
    )
    net = checks.get("network") or {}
    if net.get("skipped"):
        print("  - network: SKIPPED (--no-network)", file=sys.stderr)
    else:
        print(
            f"  - network: {'OK' if net.get('ok') else 'FAIL'} "
            f"(dns={net.get('dns_ok')}, https={net.get('https_ok')} status={net.get('https_status')})",
            file=sys.stderr,
        )
    if "live_call" in checks:
        lc = checks["live_call"]
        if lc.get("ok"):
            print(
                f"  - live_call: OK (model={lc.get('model')}, latency={lc.get('latency_ms')}ms)",
                file=sys.stderr,
            )
        else:
            print(f"  - live_call: FAIL ({lc.get('error')})", file=sys.stderr)

    if args.json:
        print_json(payload)
    return 0 if payload.get("healthy") else 1


def cmd_validate(
    args: argparse.Namespace,
    *,
    validate_fn: Callable[..., Any] = validate_post_payload,
) -> int:
    if args.file:
        p = Path(args.file).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {p}")
        content = p.read_text(encoding="utf-8")
    elif args.text:
        content = args.text
    elif not sys.stdin.isatty():
        content = sys.stdin.read()
    else:
        raise ValueError("Provide --text, --file, or pipe post text via stdin.")

    extra_banned = parse_banned_phrases_text(args.banned or "")
    res = validate_fn(
        content=content,
        platform_id=args.platform,
        workspace_id=args.workspace,
        extra_banned_phrases=extra_banned,
        register_pack_id=args.pack,
        warmth_level=args.warmth,
        language=args.language,
    )
    if args.json:
        print_json(res)
    else:
        status = "VALID" if res["is_valid"] else "INVALID"
        pack_note = (
            f" [pack={res['register_pack_id']}]" if res.get("register_pack_id") else ""
        )
        print(
            f"[{status}] {res['platform_id']}{pack_note} ({res['effective_length']}/{res['max_chars']} chars)"
        )
        for err in res["errors"]:
            print(f"  ERROR: {err}")
        for warn in res["warnings"]:
            print(f"  WARNING: {warn}")
        if res["ai_slop_found"]:
            print(f"  AI-SLOP: {', '.join(res['ai_slop_found'])}")
        drift = res.get("drift_report") or {}
        if drift.get("ngram_applied"):
            print(
                f"  DRIFT-NGRAM: egyptian_score={drift.get('egyptian_prob')} "
                f"(arabic_chars={drift.get('arabic_char_count')})"
            )
    return 0 if res["is_valid"] else 1


def cmd_export(
    args: argparse.Namespace,
    *,
    export_fn: Callable[[], str] = export_all_payload,
) -> int:
    raw_json = export_fn()
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(raw_json, encoding="utf-8")
        print(f"Exported database JSON to {out_path}")
    else:
        print(raw_json)
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    _ = args
    from post_optimizer.mcp_server import run_stdio_server

    run_stdio_server()
    return 0
