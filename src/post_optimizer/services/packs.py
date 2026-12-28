"""Register Pack catalog, Personal Dialect Pack extraction, and dual-delete service."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

import dspy

from post_optimizer.config.container import AppContainer
from post_optimizer.constants import DEFAULT_WORKSPACE_ID, INGEST_MAX_BYTES
from post_optimizer.core.pack_extractor import (
    PersonalDialectExtractorModule,
    extract_personal_pack,
)
from post_optimizer.models import PersonalPackExtractionResult, RegisterPack
from post_optimizer.repositories.register_pack_store import (
    RegisterPackStore,
    validate_pack_id,
)
from post_optimizer.services.workspaces import (
    resolve_container,
    resolve_runtime_defaults,
    resolve_workspace,
)

ALLOWED_PACK_SAMPLE_EXTENSIONS = frozenset({".md", ".markdown", ".txt"})


def _pack_store(
    container: AppContainer, custom_dir: Optional[str] = None
) -> RegisterPackStore:
    if custom_dir is not None:
        return RegisterPackStore(custom_dir=custom_dir)
    return container.register_packs


def list_packs(
    custom_dir: Optional[str] = None,
    *,
    container: Optional[AppContainer] = None,
) -> List[RegisterPack]:
    c = resolve_container(container)
    return _pack_store(c, custom_dir=custom_dir).list_packs()


def get_pack(
    pack_id: Optional[str],
    custom_dir: Optional[str] = None,
    *,
    container: Optional[AppContainer] = None,
) -> Optional[RegisterPack]:
    c = resolve_container(container)
    return _pack_store(c, custom_dir=custom_dir).get_pack(pack_id)


def list_custom_pack_ids(
    custom_dir: Optional[str] = None,
    *,
    container: Optional[AppContainer] = None,
) -> Set[str]:
    c = resolve_container(container)
    return _pack_store(c, custom_dir=custom_dir).list_custom_ids()


def list_register_packs_summary(
    custom_dir: Optional[str] = None,
    *,
    container: Optional[AppContainer] = None,
) -> Dict[str, Any]:
    c = resolve_container(container)
    store = _pack_store(c, custom_dir=custom_dir)
    packs = store.list_packs()
    custom_ids = store.list_custom_ids()
    return {
        "count": len(packs),
        "register_packs": [
            {
                "id": p.id,
                "name": p.name,
                "dialect": p.dialect,
                "domain": p.domain,
                "warmth_level": p.warmth_level,
                "description": p.description,
                "is_custom": p.id in custom_ids,
                "seed_corpus_count": len(p.seed_corpus),
                "glossary_count": len(p.glossary),
                "platforms_with_shift": sorted(p.platform_register_shifts.keys()),
            }
            for p in packs
        ],
    }


def extract_personal_pack_service(
    pack_name: str,
    *,
    samples_text: Optional[str] = None,
    samples: Optional[Sequence[str]] = None,
    file_path: Optional[str] = None,
    pack_id: Optional[str] = None,
    default_platform_id: Optional[str] = None,
    use_ai: bool = False,
    bind_workspace: bool = False,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    lm: Optional[dspy.LM] = None,
    custom_dir: Optional[str] = None,
    extractor_module: Optional[PersonalDialectExtractorModule] = None,
    max_file_bytes: int = INGEST_MAX_BYTES,
    lm_factory: Optional[Callable[..., dspy.LM]] = None,
    container: Optional[AppContainer] = None,
) -> PersonalPackExtractionResult:
    """Extract a Personal Dialect Pack, save atomically to disk, and optionally bind to workspace."""
    c = resolve_container(container)
    ws = resolve_workspace(workspace_id, container=c)
    source_input: Any
    if samples:
        source_input = list(samples)
    elif file_path and file_path.strip():
        p = Path(file_path.strip()).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Sample file not found: {p}")
        if p.suffix.lower() not in ALLOWED_PACK_SAMPLE_EXTENSIONS:
            raise ValueError(
                f"Unsupported sample file type '{p.suffix or 'none'}'. "
                f"Allowed: {', '.join(sorted(ALLOWED_PACK_SAMPLE_EXTENSIONS))}."
            )
        if p.stat().st_size > max_file_bytes:
            raise ValueError(
                f"Sample file '{p.name}' exceeds {max_file_bytes // (1024 * 1024)} MiB limit."
            )
        source_input = p.read_text(encoding="utf-8")
    elif samples_text and samples_text.strip():
        source_input = samples_text
    else:
        raise ValueError("Provide samples, samples_text, or file_path with 3+ past posts.")

    active_lm = lm
    active_adapter = None
    if use_ai:
        cfg = resolve_runtime_defaults(
            ws, model=model, adapter_key=adapter_key, container=c
        )
        create_lm = lm_factory or c.create_lm
        active_lm = active_lm or create_lm(cfg["model"], use_cache=cfg["use_cache"])
        active_adapter = c.get_adapter(cfg["adapter_key"])

    pack, meta, usage = extract_personal_pack(
        pack_name=pack_name,
        samples_or_raw_text=source_input,
        pack_id=pack_id,
        default_platform_id=default_platform_id,
        use_ai=use_ai,
        lm=active_lm,
        adapter=active_adapter,
        extractor_module=extractor_module,
    )

    store = _pack_store(c, custom_dir=custom_dir)
    saved_path = store.save_custom(pack)

    bound_ws_id = ""
    if bind_workspace:
        c.workspaces.upsert_workspace(
            ws.model_copy(
                update={
                    "default_register_pack": pack.id,
                    "default_dialect": pack.dialect,
                }
            )
        )
        bound_ws_id = ws.id

    return PersonalPackExtractionResult(
        pack=pack,
        saved_path=str(saved_path),
        samples_count=int(meta["samples_count"]),
        used_ai=bool(meta["used_ai"]),
        detected_dialect=str(meta["detected_dialect"]),
        detected_warmth=str(meta["detected_warmth"]),
        bound_workspace_id=bound_ws_id,
        warnings=list(meta["warnings"]),
        usage=usage,
    )


def delete_custom_pack(
    pack_id: str,
    custom_dir: Optional[str] = None,
    *,
    container: Optional[AppContainer] = None,
) -> bool:
    """Delete a custom pack file and atomically clear dangling SQLite references if no bundled pack remains."""
    c = resolve_container(container)
    safe_id = validate_pack_id(pack_id)
    store = _pack_store(c, custom_dir=custom_dir)
    deleted = store.delete_custom_files(safe_id)
    if deleted and store.get_pack(safe_id) is None:
        c.clear_register_pack_references(safe_id)
    return deleted
