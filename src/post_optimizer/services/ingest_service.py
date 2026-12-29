"""Content Ingest service (URL / local file / uploaded bytes / Markdown + Fact Vault save)."""

import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import dspy

from post_optimizer.config.container import AppContainer
from post_optimizer.constants import DEFAULT_WORKSPACE_ID, INGEST_MAX_BYTES
from post_optimizer.core.fact_extractor import enrich_ingest_with_lm
from post_optimizer.core.ingest import (
    IngestError,
    ingest_markdown_text,
    ingest_uploaded_file,
    ingest_url,
)
from post_optimizer.models import FactVaultEntry, IngestResult, ModelPricing
from post_optimizer.services.workspaces import (
    resolve_container,
    resolve_runtime_defaults,
    resolve_workspace,
)

ALLOWED_INGEST_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".pdf"})
ALLOWED_INGEST_ROOTS_ENV = "POST_OPTIMIZER_ALLOWED_INGEST_ROOTS"


def _validate_local_ingest_path(raw_path: str) -> Path:
    """Validate local file path existence, extension allowlist, and optional root allowlist."""
    p = Path(raw_path.strip()).expanduser()
    resolved = p.resolve()
    if not resolved.is_file():
        raise IngestError(f"File not found: {p}")

    ext = resolved.suffix.lower()
    if ext not in ALLOWED_INGEST_EXTENSIONS:
        raise IngestError(
            f"Unsupported file type '{resolved.suffix or 'none'}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_INGEST_EXTENSIONS))}."
        )

    raw_roots = (os.environ.get(ALLOWED_INGEST_ROOTS_ENV) or "").strip()
    if raw_roots:
        allowed_roots = [
            Path(r.strip()).expanduser().resolve()
            for r in raw_roots.split(os.pathsep)
            if r.strip()
        ]
        if not allowed_roots or not any(
            resolved == root or root in resolved.parents for root in allowed_roots
        ):
            target_detail = (
                f"'{p.name}' (resolves to '{resolved}')"
                if resolved != p.absolute()
                else f"'{p.name}'"
            )
            raise IngestError(
                f"Access denied: {target_detail} is outside allowed ingest roots ({ALLOWED_INGEST_ROOTS_ENV})."
            )
    return resolved


def ingest_source(
    *,
    url: Optional[str] = None,
    file_path: Optional[str] = None,
    uploaded_filename: Optional[str] = None,
    uploaded_bytes: Optional[bytes] = None,
    markdown_text: Optional[str] = None,
    filename: str = "note.md",
    save_to_vault: bool = False,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    enrich_with_ai: bool = False,
    model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
    lm: Optional[dspy.LM] = None,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
    max_file_bytes: int = INGEST_MAX_BYTES,
    lm_factory: Optional[Callable[..., dspy.LM]] = None,
    container: Optional[AppContainer] = None,
) -> Tuple[IngestResult, str, int]:
    """
    Ingest a URL, local file path, uploaded bytes, or raw Markdown/Obsidian text,
    optionally enrich via DSPy LLM, and optionally persist deduplicated facts to Fact Vault.
    Returns `(ingest_result, workspace_id, saved_to_vault_count)`.
    """
    c = resolve_container(container)
    ws = resolve_workspace(workspace_id, container=c)
    result: IngestResult

    if url and url.strip():
        result = ingest_url(url.strip(), http_get=http_get, resolver=resolver)
    elif uploaded_bytes is not None:
        if len(uploaded_bytes) > max_file_bytes:
            raise IngestError(
                f"File '{uploaded_filename or filename}' exceeds {max_file_bytes // (1024 * 1024)} MiB limit."
            )
        result = ingest_uploaded_file(uploaded_filename or filename, uploaded_bytes)
    elif file_path and file_path.strip():
        p = _validate_local_ingest_path(file_path)
        if p.stat().st_size > max_file_bytes:
            raise IngestError(
                f"File '{p.name}' exceeds {max_file_bytes // (1024 * 1024)} MiB limit."
            )
        result = ingest_uploaded_file(p.name, p.read_bytes())
    elif markdown_text and markdown_text.strip():
        result = ingest_markdown_text(markdown_text, filename=filename or "note.md")
    else:
        raise IngestError("Provide one of: url, file_path, or markdown_text.")

    if enrich_with_ai:
        cfg = resolve_runtime_defaults(
            ws, model=model, adapter_key=adapter_key, container=c
        )
        create_lm = lm_factory or c.create_lm
        active_lm = lm or create_lm(cfg["model"], use_cache=cfg["use_cache"])
        result = enrich_ingest_with_lm(
            result,
            lm=active_lm,
            adapter=c.get_adapter(cfg["adapter_key"]),
            pricing_map=pricing_map,
        )

    saved_count = 0
    if save_to_vault and result.extracted_facts:
        existing = {
            (f.category, f.content.strip().lower())
            for f in c.knowledge.list_facts(ws.id)
        }
        for cand in result.extracted_facts:
            key = (cand.category, cand.content.strip().lower())
            if key not in existing:
                c.knowledge.upsert_fact(
                    FactVaultEntry(
                        workspace_id=ws.id,
                        category=cand.category,
                        content=cand.content.strip(),
                        banned_phrases=[],
                    )
                )
                existing.add(key)
                saved_count += 1

    return result, ws.id, saved_count
