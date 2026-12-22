"""
Lightweight Headless CLI for DSPy Social Content Optimizer (Phase 3 / v11 — zero Streamlit).
Invoke via `post-optimizer <command>` or `python -m post_optimizer.cli <command>`.

Commands:
- workspaces list | create
- facts list | add
- packs list | extract | delete
- glossary list | add
- doctor
- validate
- ingest
- generate
- campaign
- cascade
- export
- mcp
"""

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from post_optimizer import __version__
from post_optimizer.constants import (
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_PERSONA_ID,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_WORKSPACE_ID,
    FACT_VAULT_CATEGORIES,
    GLOSSARY_KINDS,
    INGEST_MAX_BYTES,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.helpers import format_thread_for_export, parse_banned_phrases_text
from post_optimizer.platforms import PLATFORM_PROFILES, get_platform_profile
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


def _configure_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _resolve_input_text(
    text: Optional[str] = None,
    file_path: Optional[str] = None,
    url: Optional[str] = None,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> str:
    if text and text.strip():
        return text.strip()
    if file_path and file_path.strip():
        ingested = ingest_source_payload(
            file_path=file_path.strip(), workspace_id=workspace_id
        )
        return str(ingested.get("summary") or ingested.get("raw_text") or "").strip()
    if url and url.strip():
        ingested = ingest_source_payload(url=url.strip(), workspace_id=workspace_id)
        return str(ingested.get("summary") or ingested.get("raw_text") or "").strip()
    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            return piped
    raise ValueError("Provide --text, --file, --url, or pipe text via stdin.")


def _cmd_workspaces(args: argparse.Namespace) -> int:
    if args.ws_action == "list":
        payload = list_workspaces_payload()
        if args.json:
            _print_json(payload)
        else:
            for ws in payload["workspaces"]:
                plats = ", ".join(ws["active_platforms"])
                pack_part = (
                    f" | pack={ws['default_register_pack']}"
                    if ws.get("default_register_pack")
                    else ""
                )
                print(
                    f"- {ws['id']} ({ws['name']}) | persona={ws['default_persona']} "
                    f"| dialect={ws['default_dialect']}{pack_part} | platforms=[{plats}]"
                )
        return 0

    if args.ws_action == "create":
        platforms = (
            [p.strip() for p in args.platforms.split(",") if p.strip()]
            if args.platforms
            else None
        )
        created = create_workspace_payload(
            name=args.name,
            active_platforms=platforms,
            default_persona=args.persona,
            default_dialect=args.dialect,
            default_register_pack=args.pack or DEFAULT_REGISTER_PACK_ID,
        )
        if args.json:
            _print_json(created)
        else:
            pack_note = (
                f", pack={created['default_register_pack']}"
                if created.get("default_register_pack")
                else ""
            )
            print(f"Created workspace '{created['name']}' (id={created['id']}{pack_note}).")
        return 0

    return 2


def _cmd_packs(args: argparse.Namespace) -> int:
    if args.packs_action == "list":
        payload = list_register_packs_payload()
        if args.json:
            _print_json(payload)
        else:
            print(f"Register Packs ({payload['count']}):")
            for pack in payload["register_packs"]:
                custom_tag = " [custom]" if pack.get("is_custom") else ""
                print(
                    f"- {pack['id']} ({pack['name']}){custom_tag} | dialect={pack['dialect']} "
                    f"| warmth={pack['warmth_level']} | seeds={pack['seed_corpus_count']} "
                    f"| glossary={pack['glossary_count']}"
                )
        return 0

    if args.packs_action == "extract":
        raw_text: Optional[str] = args.text
        if not args.file and not (raw_text and raw_text.strip()) and not sys.stdin.isatty():
            raw_text = sys.stdin.read()
        with contextlib.redirect_stdout(sys.stderr):
            res = extract_personal_pack_payload(
                pack_name=args.name,
                samples_text=raw_text,
                file_path=args.file,
                pack_id=args.pack_id,
                default_platform_id=args.platform,
                use_ai=bool(args.ai),
                bind_workspace=bool(args.bind_workspace),
                workspace_id=args.workspace,
                model=args.model,
                adapter_key=args.adapter,
            )
        if args.json:
            _print_json(res)
        else:
            pack = res["pack"]
            print(
                f"Extracted Personal Dialect Pack '{pack['name']}' (id={pack['id']}) "
                f"from {res['samples_count']} sample(s) -> {res['saved_path']}"
            )
            print(
                f"  dialect={res['detected_dialect']} | warmth={res['detected_warmth']} "
                f"| seeds={len(pack['seed_corpus'])} | glossary={len(pack['glossary'])} "
                f"| ai={'yes' if res['used_ai'] else 'no ($0 heuristic)'}"
            )
            if res.get("bound_workspace_id"):
                print(f"  Bound as default pack for workspace '{res['bound_workspace_id']}'.")
            for warn in res.get("warnings") or []:
                print(f"  WARNING: {warn}", file=sys.stderr)
        return 0

    if args.packs_action == "delete":
        res = delete_custom_pack_payload(args.pack_id)
        if args.json:
            _print_json(res)
        else:
            if res["deleted"]:
                print(f"Deleted custom register pack '{res['id']}'.")
            else:
                print(f"Custom register pack '{res['id']}' not found (bundled packs cannot be deleted).")
        return 0 if res["deleted"] else 1

    return 2


def _cmd_glossary(args: argparse.Namespace) -> int:
    if args.glossary_action == "list":
        payload = get_glossary_payload(
            workspace_id=args.workspace,
            register_pack_id=args.pack,
            query_text=args.match,
        )
        if args.json:
            _print_json(payload)
        else:
            entries = (
                payload["matched_entries"]
                if args.match
                else payload["merged_entries"]
            )
            header = (
                f"Matched Glossary ({len(entries)})"
                if args.match
                else f"Merged Glossary ({len(entries)} total, {payload['workspace_entries_count']} workspace overrides)"
            )
            print(f"{header} — Workspace '{payload['workspace_name']}'")
            for entry in entries:
                variants = ", ".join(entry.get("variants") or [])
                v_note = f" [variants: {variants}]" if variants else ""
                print(
                    f"- [{entry['priority']}] ({entry['kind']}) {entry['source']} -> {entry['target']}{v_note}"
                )
        return 0

    if args.glossary_action == "add":
        variants = parse_banned_phrases_text(args.variants) if args.variants else []
        saved = add_glossary_entry_payload(
            source=args.source,
            target=args.target,
            workspace_id=args.workspace,
            variants=variants,
            kind=args.kind,
            priority=args.priority,
        )
        if args.json:
            _print_json(saved)
        else:
            print(
                f"Saved glossary entry #{saved['id']} ({saved['kind']}, priority={saved['priority']}): "
                f"{saved['source']} -> {saved['target']} (workspace={saved['workspace_id']})."
            )
        return 0

    return 2


def _cmd_facts(args: argparse.Namespace) -> int:
    if args.facts_action == "list":
        payload = get_fact_vault_payload(workspace_id=args.workspace)
        if args.json:
            _print_json(payload)
        else:
            print(
                f"Workspace: {payload['workspace_name']} ({payload['workspace_id']}) — "
                f"{payload['facts_count']} fact(s), {len(payload['banned_phrases'])} banned phrase(s)"
            )
            for fact in payload["facts"]:
                line = f"- [{fact['category']}] {fact['content']}"
                if fact["banned_phrases"]:
                    line += f" | banned: {', '.join(fact['banned_phrases'])}"
                print(line)
        return 0

    if args.facts_action == "add":
        banned = parse_banned_phrases_text(args.banned or "")
        saved = add_fact_payload(
            workspace_id=args.workspace,
            category=args.category,
            content=args.content or "",
            banned_phrases=banned,
        )
        if args.json:
            _print_json(saved)
        else:
            print(
                f"Saved fact #{saved['id']} to workspace '{saved['workspace_id']}' "
                f"([{saved['category']}])."
            )
        return 0

    return 2


def _emit_debug_output(
    debug_ctx: Optional[dict],
    *,
    show_examples: bool = False,
    debug_prompt: bool = False,
) -> None:
    """Write retrieved exemplars and full prompt context strictly to stderr so stdout/--json stay clean."""
    if not debug_ctx or not (show_examples or debug_prompt):
        return

    if show_examples or debug_prompt:
        examples = list(debug_ctx.get("style_examples") or [])
        print(f"\n[DEBUG] Retrieved Style Examples ({len(examples)}):", file=sys.stderr)
        for idx, ex in enumerate(examples, start=1):
            print(f"--- Example #{idx} ---\n{ex}", file=sys.stderr)

    if debug_prompt:
        pack_id = debug_ctx.get("register_pack_id") or "(none)"
        pack_name = debug_ctx.get("register_pack_name") or ""
        print(
            f"\n[DEBUG] Active Register Pack: {pack_id}"
            + (f" ({pack_name})" if pack_name else ""),
            file=sys.stderr,
        )
        warmth = debug_ctx.get("warmth_level")
        if warmth:
            print(f"[DEBUG] Warmth / Register Dial: {warmth}", file=sys.stderr)
        shift = debug_ctx.get("platform_shift")
        if shift:
            print(f"[DEBUG] Platform Register Shift: {shift}", file=sys.stderr)

        matched_gl = list(debug_ctx.get("matched_glossary") or [])
        print(f"[DEBUG] Matched Glossary ({len(matched_gl)}):", file=sys.stderr)
        for item in matched_gl:
            print(
                f"  - [{item.get('priority')}] ({item.get('kind')}) "
                f"{item.get('source')} -> {item.get('target')}",
                file=sys.stderr,
            )

        fv = (debug_ctx.get("fact_vault_text") or "").strip()
        if fv:
            print(f"\n[DEBUG] Fact Vault Grounding:\n{fv}", file=sys.stderr)

        pctx = (debug_ctx.get("platform_context") or "").strip()
        if pctx:
            print(f"\n[DEBUG] Constructed Prompt Context:\n{pctx}", file=sys.stderr)


def _cmd_doctor(args: argparse.Namespace) -> int:
    payload = doctor_payload(
        live_check=bool(args.live),
        model=args.model,
        adapter_key=args.adapter,
        check_network=not bool(args.no_network),
    )
    checks = payload.get("checks") or {}
    # Always emit human-readable diagnostics to stderr (matching targem --doctor convention)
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
        _print_json(payload)
    return 0 if payload.get("healthy") else 1


def _cmd_validate(args: argparse.Namespace) -> int:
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
    res = validate_post_payload(
        content=content,
        platform_id=args.platform,
        workspace_id=args.workspace,
        extra_banned_phrases=extra_banned,
        register_pack_id=args.pack,
        warmth_level=args.warmth,
        language=args.language,
    )
    if args.json:
        _print_json(res)
    else:
        status = "VALID" if res["is_valid"] else "INVALID"
        pack_note = f" [pack={res['register_pack_id']}]" if res.get("register_pack_id") else ""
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


def _cmd_ingest(args: argparse.Namespace) -> int:
    with contextlib.redirect_stdout(sys.stderr):
        res = ingest_source_payload(
            url=args.url,
            file_path=args.file,
            save_to_vault=args.save_vault,
            workspace_id=args.workspace,
            enrich_with_ai=args.ai,
            model=args.model,
            adapter_key=args.adapter,
        )
    if args.json:
        _print_json(res)
    else:
        print(f"Imported ({res['source_type']}): {res['title'] or res['source_ref']}")
        if res.get("tags"):
            print("Tags: " + ", ".join(f"#{t}" for t in res["tags"]))
        print("\n--- Summary ---\n")
        print(res["summary"])
        if res["extracted_facts"]:
            print(f"\n--- Extracted Facts ({len(res['extracted_facts'])}) ---")
            for fact in res["extracted_facts"]:
                print(f"- [{fact['category']}] {fact['content']}")
        if args.save_vault:
            print(
                f"\nSaved {res['saved_to_vault_count']} new fact(s) to workspace '{res['workspace_id']}'."
            )
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    idea = _resolve_input_text(
        text=args.text,
        file_path=args.file,
        url=args.url,
        workspace_id=args.workspace,
    )
    want_debug = bool(args.debug_prompt or args.show_examples)
    with contextlib.redirect_stdout(sys.stderr):
        res = generate_post_payload(
            input_text=idea,
            platform_id=args.platform,
            workspace_id=args.workspace,
            persona_id=args.persona,
            language=args.language,
            arabic_dialect=args.dialect,
            register_pack_id=args.pack,
            warmth_level=args.warmth,
            strategy=args.strategy,
            voice_strategy=args.voice_strategy,
            polish_draft=args.polish_draft,
            target_parts=args.parts,
            model=args.model,
            evaluator_model=args.evaluator_model,
            adapter_key=args.adapter,
            save_run=not args.no_save,
            include_debug=want_debug,
        )
    _emit_debug_output(
        res.get("debug_context"),
        show_examples=bool(args.show_examples),
        debug_prompt=bool(args.debug_prompt),
    )
    if args.json:
        _print_json(res)
    else:
        content = res["best_content"]
        if isinstance(content, list):
            prof = get_platform_profile(res["platform_id"])
            prefix = "Slide" if prof.id == "instagram_carousel" else ""
            print(
                format_thread_for_export(content, add_numbering=True, item_label=prefix)
            )
        else:
            print(str(content))
        if res.get("ai_slop_found"):
            print(
                f"\n[AI-Slop Warning]: {', '.join(res['ai_slop_found'])}",
                file=sys.stderr,
            )
        drift = res.get("drift_report") or {}
        if drift.get("warnings"):
            print(
                f"[Drift Warning]: {' | '.join(drift['warnings'])}",
                file=sys.stderr,
            )
    return 0


def _cmd_campaign(args: argparse.Namespace) -> int:
    brief = _resolve_input_text(
        text=args.text,
        file_path=args.file,
        url=args.url,
        workspace_id=args.workspace,
    )
    angles = (
        [a.strip() for a in args.angles.split(",") if a.strip()]
        if args.angles
        else None
    )
    want_debug = bool(args.debug_prompt or args.show_examples)
    with contextlib.redirect_stdout(sys.stderr):
        res = generate_campaign_payload(
            source_brief=brief,
            platform_id=args.platform,
            workspace_id=args.workspace,
            angle_ids=angles,
            persona_id=args.persona,
            language=args.language,
            arabic_dialect=args.dialect,
            register_pack_id=args.pack,
            warmth_level=args.warmth,
            voice_strategy=args.voice_strategy,
            target_parts=args.parts,
            model=args.model,
            adapter_key=args.adapter,
            include_debug=want_debug,
        )
    _emit_debug_output(
        res.get("debug_context"),
        show_examples=bool(args.show_examples),
        debug_prompt=bool(args.debug_prompt),
    )
    output_str = (
        json.dumps(res, indent=2, ensure_ascii=False)
        if args.format == "json"
        else str(res["markdown"])
    )
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_str, encoding="utf-8")
        print(f"Wrote weekly campaign ({len(res['posts'])} angles) to {out_path}")
    else:
        print(output_str)
    return 0


def _cmd_cascade(args: argparse.Namespace) -> int:
    if args.text and args.text.strip():
        raw = args.text.strip()
    elif args.file and args.file.strip():
        p = Path(args.file.strip()).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Anchor post file not found: {p}")
        if p.stat().st_size > INGEST_MAX_BYTES:
            raise ValueError(
                f"Anchor post file '{p.name}' exceeds {INGEST_MAX_BYTES // (1024 * 1024)} MiB limit."
            )
        raw = p.read_text(encoding="utf-8").strip()
        if not raw:
            raise ValueError(f"Anchor post file is empty: {p}")
    elif not sys.stdin.isatty():
        raw = sys.stdin.read().strip()
        if not raw:
            raise ValueError("Provide --text, --file, or pipe anchor post text via stdin.")
    else:
        raise ValueError("Provide --text, --file, or pipe anchor post text via stdin.")
    src_prof = get_platform_profile(args.source_platform)
    anchor_content: object = (
        [p.strip() for p in raw.replace("\r\n", "\n").split("\n---\n") if p.strip()]
        if src_prof.kind == "multi"
        else raw
    )
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    want_debug = bool(args.debug_prompt or args.show_examples)
    with contextlib.redirect_stdout(sys.stderr):
        res = cascade_repurpose_payload(
            anchor_content=anchor_content,  # type: ignore[arg-type]
            source_platform_id=args.source_platform,
            target_platform_ids=targets,
            original_concept=args.concept or "",
            workspace_id=args.workspace,
            persona_id=args.persona,
            language=args.language,
            arabic_dialect=args.dialect,
            register_pack_id=args.pack,
            warmth_level=args.warmth,
            target_parts=args.parts,
            model=args.model,
            adapter_key=args.adapter,
            include_debug=want_debug,
        )
    _emit_debug_output(
        res.get("debug_context"),
        show_examples=bool(args.show_examples),
        debug_prompt=bool(args.debug_prompt),
    )
    if args.json:
        _print_json(res)
    else:
        for draft in res["drafts"]:
            print(f"=== {draft['platform_label']} ({draft.get('char_info', '')}) ===")
            if draft.get("error"):
                print(f"ERROR: {draft['error']}\n")
                continue
            content = draft["content"]
            if isinstance(content, list):
                prefix = "Slide" if draft["platform_id"] == "instagram_carousel" else ""
                print(
                    format_thread_for_export(
                        content, add_numbering=True, item_label=prefix
                    )
                )
            else:
                print(str(content))
            if draft.get("visual_suggestion"):
                print(f"\nVisual: {draft['visual_suggestion']}")
            print()
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    raw_json = export_all_payload()
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(raw_json, encoding="utf-8")
        print(f"Exported database JSON to {out_path}")
    else:
        print(raw_json)
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    _ = args
    from post_optimizer.mcp_server import run_stdio_server

    run_stdio_server()
    return 0


def build_parser() -> argparse.ArgumentParser:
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
    ws_p.set_defaults(func=_cmd_workspaces)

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
    pk_ext.add_argument("--text", default=None, help="Past posts separated by ---")
    pk_ext.add_argument("--file", default=None, help="Local .txt/.md file containing 3–10 past posts")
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
    pk_p.set_defaults(func=_cmd_packs)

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
    gl_add.add_argument("--variants", default="", help="Comma-separated variants")
    gl_add.add_argument("--kind", default="prefer_arabic", choices=GLOSSARY_KINDS)
    gl_add.add_argument("--priority", type=int, default=75)
    gl_add.add_argument("--json", action="store_true")
    gl_p.set_defaults(func=_cmd_glossary)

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
    f_p.set_defaults(func=_cmd_facts)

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
    doc_p.set_defaults(func=_cmd_doctor)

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
    v_p.add_argument("--text", default=None)
    v_p.add_argument("--file", default=None)
    v_p.add_argument("--banned", default="", help="Extra comma-separated banned phrases")
    v_p.add_argument("--json", action="store_true")
    v_p.set_defaults(func=_cmd_validate)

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
    i_p.set_defaults(func=_cmd_ingest)

    # generate
    g_p = sub.add_parser("generate", help="Generate/optimize a platform-native social post")
    g_p.add_argument("--text", default=None, help="Raw idea or draft text")
    g_p.add_argument("--file", default=None, help="Local Markdown/Obsidian/PDF file")
    g_p.add_argument("--url", default=None, help="Public URL to ingest and draft from")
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
        choices=["dynamic_few_shot", "gepa", "hybrid"],
    )
    g_p.add_argument("--polish-draft", action="store_true")
    g_p.add_argument("--parts", type=int, default=5)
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
    g_p.set_defaults(func=_cmd_generate)

    # campaign
    c_p = sub.add_parser(
        "campaign", help="Generate a 3-5 angle weekly campaign from one brief or file"
    )
    c_p.add_argument("--text", default=None)
    c_p.add_argument("--file", default=None)
    c_p.add_argument("--url", default=None)
    c_p.add_argument("--platform", default="linkedin_post", choices=list(PLATFORM_PROFILES.keys()))
    c_p.add_argument("--workspace", default=DEFAULT_WORKSPACE_ID)
    c_p.add_argument(
        "--angles",
        default=None,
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
        choices=["dynamic_few_shot", "gepa", "hybrid"],
    )
    c_p.add_argument("--parts", type=int, default=5)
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
    c_p.set_defaults(func=_cmd_campaign)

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
        help="Comma-separated target platform IDs (e.g. linkedin_post,instagram_post)",
    )
    cas_p.add_argument("--text", default=None)
    cas_p.add_argument("--file", default=None)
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
    cas_p.add_argument("--parts", type=int, default=5)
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
    cas_p.set_defaults(func=_cmd_cascade)

    # export
    ex_p = sub.add_parser("export", help="Export the entire SQLite database as JSON")
    ex_p.add_argument("--out", default=None, help="Destination JSON file path")
    ex_p.set_defaults(func=_cmd_export)

    # mcp
    m_p = sub.add_parser("mcp", help="Run the STDIO MCP server for IDEs / Obsidian")
    m_p.set_defaults(func=_cmd_mcp)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
