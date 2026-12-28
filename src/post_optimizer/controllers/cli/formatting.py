"""Shared CLI output formatting, UTF-8 stream setup, and stderr debug telemetry helpers."""

import json
import sys
from typing import Optional


def configure_utf8_streams() -> None:
    """Best-effort UTF-8 stream reconfiguration for Windows/POSIX terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def print_json(data: object) -> None:
    """Emit UTF-8 formatted JSON to stdout."""
    print(json.dumps(data, indent=2, ensure_ascii=False))


def emit_debug_output(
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
