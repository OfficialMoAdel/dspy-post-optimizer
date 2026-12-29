"""CLI command handlers for Register Packs, Preferred Glossary, and Fact Vault."""

import argparse
import contextlib
import sys
from typing import Any, Callable, Optional

from post_optimizer.controllers.cli.formatting import print_json
from post_optimizer.service import (
    add_fact_payload,
    add_glossary_entry_payload,
    delete_custom_pack_payload,
    extract_personal_pack_payload,
    get_fact_vault_payload,
    get_glossary_payload,
    list_register_packs_payload,
)
from post_optimizer.shared.text import parse_banned_phrases_text


def cmd_packs(
    args: argparse.Namespace,
    *,
    list_packs_fn: Callable[..., Any] = list_register_packs_payload,
    extract_pack_fn: Callable[..., Any] = extract_personal_pack_payload,
    delete_pack_fn: Callable[..., Any] = delete_custom_pack_payload,
) -> int:
    if args.packs_action == "list":
        payload = list_packs_fn()
        if args.json:
            print_json(payload)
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
            res = extract_pack_fn(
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
            print_json(res)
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
        res = delete_pack_fn(args.pack_id)
        if args.json:
            print_json(res)
        else:
            if res["deleted"]:
                print(f"Deleted custom register pack '{res['id']}'.")
            else:
                print(
                    f"Custom register pack '{res['id']}' not found (bundled packs cannot be deleted)."
                )
        return 0 if res["deleted"] else 1

    return 2


def cmd_glossary(
    args: argparse.Namespace,
    *,
    get_glossary_fn: Callable[..., Any] = get_glossary_payload,
    add_glossary_fn: Callable[..., Any] = add_glossary_entry_payload,
) -> int:
    if args.glossary_action == "list":
        payload = get_glossary_fn(
            workspace_id=args.workspace,
            register_pack_id=args.pack,
            query_text=args.match,
        )
        if args.json:
            print_json(payload)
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
        variant_list = (
            parse_banned_phrases_text(args.variants)
            if args.variants is not None
            else None
        )
        saved = add_glossary_fn(
            source=args.source,
            target=args.target,
            workspace_id=args.workspace,
            variants=variant_list,
            kind=args.kind,
            priority=args.priority,
        )
        if args.json:
            print_json(saved)
        else:
            print(
                f"Saved glossary entry #{saved['id']} ({saved['kind']}, priority={saved['priority']}): "
                f"{saved['source']} -> {saved['target']} (workspace={saved['workspace_id']})."
            )
        return 0

    return 2


def cmd_facts(
    args: argparse.Namespace,
    *,
    get_facts_fn: Callable[..., Any] = get_fact_vault_payload,
    add_fact_fn: Callable[..., Any] = add_fact_payload,
) -> int:
    if args.facts_action == "list":
        payload = get_facts_fn(workspace_id=args.workspace)
        if args.json:
            print_json(payload)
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
        saved = add_fact_fn(
            workspace_id=args.workspace,
            category=args.category,
            content=args.content or "",
            banned_phrases=banned,
        )
        if args.json:
            print_json(saved)
        else:
            print(
                f"Saved fact #{saved['id']} to workspace '{saved['workspace_id']}' "
                f"([{saved['category']}])."
            )
        return 0

    return 2
