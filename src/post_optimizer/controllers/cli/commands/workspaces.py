"""CLI command handlers for workspaces (`workspaces list | create`)."""

import argparse
from typing import Any, Callable

from post_optimizer.constants import DEFAULT_REGISTER_PACK_ID
from post_optimizer.controllers.cli.formatting import print_json
from post_optimizer.service import (
    create_workspace_payload,
    list_workspaces_payload,
)


def cmd_workspaces(
    args: argparse.Namespace,
    *,
    list_workspaces_fn: Callable[..., Any] = list_workspaces_payload,
    create_workspace_fn: Callable[..., Any] = create_workspace_payload,
) -> int:
    if args.ws_action == "list":
        payload = list_workspaces_fn()
        if args.json:
            print_json(payload)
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
        created = create_workspace_fn(
            name=args.name,
            active_platforms=platforms,
            default_persona=args.persona,
            default_dialect=args.dialect,
            default_register_pack=args.pack or DEFAULT_REGISTER_PACK_ID,
        )
        if args.json:
            print_json(created)
        else:
            pack_note = (
                f", pack={created['default_register_pack']}"
                if created.get("default_register_pack")
                else ""
            )
            print(
                f"Created workspace '{created['name']}' (id={created['id']}{pack_note})."
            )
        return 0

    return 2
