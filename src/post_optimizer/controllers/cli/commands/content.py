"""CLI command handlers for ingest, generate, campaign, and cascade workflows."""

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional, Union

from post_optimizer.constants import (
    CAMPAIGN_MIN_ANGLES,
    DEFAULT_WORKSPACE_ID,
    INGEST_MAX_BYTES,
)
from post_optimizer.controllers.cli.formatting import emit_debug_output, print_json
from post_optimizer.platforms import get_platform_profile
from post_optimizer.service import (
    cascade_repurpose_payload,
    generate_campaign_payload,
    generate_post_payload,
    ingest_source_payload,
)
from post_optimizer.shared.text import format_thread_for_export


def resolve_input_text(
    text: Optional[str] = None,
    file_path: Optional[str] = None,
    url: Optional[str] = None,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    ingest_fn: Callable[..., Any] = ingest_source_payload,
) -> str:
    if text and text.strip():
        return text.strip()
    if file_path and file_path.strip():
        ingested = ingest_fn(
            file_path=file_path.strip(), workspace_id=workspace_id
        )
        return str(ingested.get("summary") or ingested.get("raw_text") or "").strip()
    if url and url.strip():
        ingested = ingest_fn(url=url.strip(), workspace_id=workspace_id)
        return str(ingested.get("summary") or ingested.get("raw_text") or "").strip()
    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            return piped
    raise ValueError("Provide --text, --file, --url, or pipe text via stdin.")


def cmd_ingest(
    args: argparse.Namespace,
    *,
    ingest_fn: Callable[..., Any] = ingest_source_payload,
) -> int:
    with contextlib.redirect_stdout(sys.stderr):
        res = ingest_fn(
            url=args.url,
            file_path=args.file,
            save_to_vault=args.save_vault,
            workspace_id=args.workspace,
            enrich_with_ai=args.ai,
            model=args.model,
            adapter_key=args.adapter,
        )
    if args.json:
        print_json(res)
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


def cmd_generate(
    args: argparse.Namespace,
    *,
    generate_fn: Callable[..., Any] = generate_post_payload,
    ingest_fn: Callable[..., Any] = ingest_source_payload,
) -> int:
    idea = resolve_input_text(
        text=args.text,
        file_path=args.file,
        url=args.url,
        workspace_id=args.workspace,
        ingest_fn=ingest_fn,
    )
    want_debug = bool(args.debug_prompt or args.show_examples)
    with contextlib.redirect_stdout(sys.stderr):
        res = generate_fn(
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
    emit_debug_output(
        res.get("debug_context"),
        show_examples=bool(args.show_examples),
        debug_prompt=bool(args.debug_prompt),
    )
    if args.json:
        print_json(res)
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


def cmd_campaign(
    args: argparse.Namespace,
    *,
    campaign_fn: Callable[..., Any] = generate_campaign_payload,
    ingest_fn: Callable[..., Any] = ingest_source_payload,
) -> int:
    brief = resolve_input_text(
        text=args.text,
        file_path=args.file,
        url=args.url,
        workspace_id=args.workspace,
        ingest_fn=ingest_fn,
    )
    angles = (
        [a.strip() for a in args.angles.split(",") if a.strip()]
        if args.angles
        else None
    )
    if angles is not None and len(angles) < CAMPAIGN_MIN_ANGLES:
        print(
            f"[Note] --angles received {len(angles)} unique angle(s); "
            f"campaign generator will pad to {CAMPAIGN_MIN_ANGLES} angles using defaults.",
            file=sys.stderr,
        )
    want_debug = bool(args.debug_prompt or args.show_examples)
    with contextlib.redirect_stdout(sys.stderr):
        res = campaign_fn(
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
    emit_debug_output(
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


def cmd_cascade(
    args: argparse.Namespace,
    *,
    cascade_fn: Callable[..., Any] = cascade_repurpose_payload,
) -> int:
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
    anchor_content: Union[str, List[str]] = (
        [p.strip() for p in raw.replace("\r\n", "\n").split("\n---\n") if p.strip()]
        if src_prof.kind == "multi"
        else raw
    )
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    want_debug = bool(args.debug_prompt or args.show_examples)
    with contextlib.redirect_stdout(sys.stderr):
        res = cascade_fn(
            anchor_content=anchor_content,
            source_platform_id=args.source_platform,
            target_platform_ids=targets,
            original_concept=args.concept or "",
            workspace_id=args.workspace,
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
    emit_debug_output(
        res.get("debug_context"),
        show_examples=bool(args.show_examples),
        debug_prompt=bool(args.debug_prompt),
    )
    if args.json:
        print_json(res)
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
