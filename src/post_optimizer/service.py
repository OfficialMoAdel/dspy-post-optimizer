"""
Headless Pure-Python Service Layer (Phase 3 / v11 — zero Streamlit dependency).
Provides clean, JSON-serializable operations over the decoupled Core Engine and SQLite
persistence layer so CLI, MCP server, scripts, and future APIs share one single source of truth.
"""

import os
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import dspy
from dotenv import dotenv_values

from post_optimizer.constants import (
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_CAMPAIGN_ANGLE_IDS,
    DEFAULT_LANGUAGE,
    DEFAULT_PERSONA_ID,
    DEFAULT_PLATFORM_ID,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_VOICE_STRATEGY,
    DEFAULT_WARMTH_LEVEL,
    DEFAULT_WORKSPACE_ID,
    ENV_FILE,
    GLOSSARY_KINDS,
    INGEST_MAX_BYTES,
    OPENROUTER_API_BASE,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.core.angles import (
    PairwiseJudgeModule,
    PairwiseTournamentOptimizer,
    ParallelAngleExplorerModule,
)
from post_optimizer.core.campaign import (
    MultiAngleCampaignGeneratorModule,
    export_campaign_markdown,
)
from post_optimizer.core.cascade import CascadeRepurposerModule
from post_optimizer.core.drift_gate import evaluate_drift
from post_optimizer.core.evaluator import ThreadEvaluatorModule, TweetEvaluatorModule
from post_optimizer.core.gepa_trainer import (
    apply_compiled_profile_to_module,
    get_profile_info,
)
from post_optimizer.core.glossary import (
    format_glossary_for_prompt,
    match_glossary_entries,
    merge_glossary_entries,
)
from post_optimizer.core.hill_climbing import (
    HillClimbingOptimizer,
    SurgicalThreadOptimizer,
)
from post_optimizer.core.ingest import (
    IngestError,
    enrich_ingest_with_lm,
    ingest_markdown_text,
    ingest_uploaded_file,
    ingest_url,
)
from post_optimizer.core.pack_extractor import (
    PersonalDialectExtractorModule,
    extract_and_save_personal_pack,
)
from post_optimizer.core.register_packs import (
    delete_custom_register_pack,
    get_register_pack,
    list_custom_register_pack_ids,
    list_register_packs,
)
from post_optimizer.core.single_generator import TweetGeneratorModule
from post_optimizer.core.thread_engine import (
    SurgicalTweetRefinerModule,
    ThreadDrafterModule,
    ThreadOutlineModule,
)
from post_optimizer.core.validators import PostValidator
from post_optimizer.core.voice_learning import retrieve_dynamic_few_shot_winners
from post_optimizer.helpers import (
    collect_lm_history_usage,
    detect_ai_slop,
    find_banned_phrases,
    format_fact_vault_for_prompt,
    slugify_workspace_id,
    snapshot_lm_history,
)
from post_optimizer.lm_factory import (
    create_evaluator_lm,
    create_isolated_lm,
    get_api_key_fingerprint,
    get_dspy_adapter,
)
from post_optimizer.models import (
    FactVaultEntry,
    GlossaryEntry,
    IngestResult,
    OptimizationRecord,
    RegisterPack,
    TokenUsage,
    Workspace,
)
from post_optimizer.platforms import (
    PLATFORM_PROFILES,
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
)
from post_optimizer.utils import (
    delete_glossary_entry,
    ensure_database_migrated,
    export_database_json,
    get_database,
    get_workspace,
    list_facts,
    list_glossary,
    list_workspaces,
    load_all_platform_categories,
    load_optimization_history,
    load_settings,
    save_optimization_history,
    upsert_fact,
    upsert_glossary_entry,
    upsert_workspace,
)


def _resolve_workspace(workspace_id: Optional[str]) -> Workspace:
    ensure_database_migrated()
    ws_id = (workspace_id or "").strip() or DEFAULT_WORKSPACE_ID
    ws = get_workspace(ws_id)
    if ws is not None:
        return ws
    if ws_id != DEFAULT_WORKSPACE_ID:
        raise ValueError(f"Workspace '{ws_id}' not found.")
    fallback = get_workspace(DEFAULT_WORKSPACE_ID)
    assert fallback is not None
    return fallback


def _resolve_runtime_defaults(
    workspace: Workspace,
    platform_id: Optional[str] = None,
    persona_id: Optional[str] = None,
    language: Optional[str] = None,
    arabic_dialect: Optional[str] = None,
    register_pack_id: Optional[str] = None,
    warmth_level: Optional[str] = None,
    voice_strategy: Optional[str] = None,
    model: Optional[str] = None,
    evaluator_model: Optional[str] = None,
    adapter_key: Optional[str] = None,
) -> Dict[str, Any]:
    settings = load_settings()
    ws_platforms = list(workspace.active_platforms or DEFAULT_ACTIVE_PLATFORMS)
    pid = (platform_id or "").strip() or (
        settings.get("platform_id")
        if workspace.id == DEFAULT_WORKSPACE_ID
        else ws_platforms[0]
    )
    if pid not in PLATFORM_PROFILES:
        pid = DEFAULT_PLATFORM_ID

    explicit_pack = (register_pack_id or "").strip() if register_pack_id is not None else ""
    if explicit_pack.lower() in ("none", "off"):
        resolved_pack_id = ""
    elif explicit_pack:
        resolved_pack_id = explicit_pack
    else:
        resolved_pack_id = (
            (workspace.default_register_pack or "").strip()
            or str(settings.get("register_pack_id") or "").strip()
        )
    register_pack = get_register_pack(resolved_pack_id) if resolved_pack_id else None
    if resolved_pack_id and register_pack is None and explicit_pack:
        raise ValueError(f"Register pack '{resolved_pack_id}' not found.")

    explicit_warmth = (warmth_level or "").strip() if warmth_level is not None else ""
    if explicit_warmth.lower() in ("none", "off", "auto"):
        resolved_warmth = ""
    elif explicit_warmth:
        if explicit_warmth not in WARMTH_LEVEL_ORDER:
            raise ValueError(
                f"Invalid warmth_level '{explicit_warmth}'. Choose one of: {', '.join(WARMTH_LEVEL_ORDER)}."
            )
        resolved_warmth = explicit_warmth
    else:
        saved_warmth = str(settings.get("warmth_level") or DEFAULT_WARMTH_LEVEL).strip()
        resolved_warmth = saved_warmth if saved_warmth in WARMTH_LEVEL_ORDER else ""

    return {
        "platform": get_platform_profile(pid),
        "persona": get_persona_preset(
            (persona_id or "").strip() or workspace.default_persona or DEFAULT_PERSONA_ID
        ),
        "language": (language or "").strip()
        or str(settings.get("language") or DEFAULT_LANGUAGE),
        "arabic_dialect": (arabic_dialect or "").strip()
        or (register_pack.dialect if register_pack else "")
        or workspace.default_dialect
        or str(settings.get("arabic_dialect") or DEFAULT_ARABIC_DIALECT),
        "register_pack_id": register_pack.id if register_pack else "",
        "register_pack": register_pack,
        "warmth_level": resolved_warmth,
        "voice_strategy": (voice_strategy or "").strip()
        or str(settings.get("voice_strategy") or DEFAULT_VOICE_STRATEGY),
        "model": (model or "").strip() or str(settings.get("selected_model")),
        "evaluator_model": (evaluator_model or "").strip()
        or (model or "").strip()
        or str(settings.get("evaluator_model") or settings.get("selected_model")),
        "adapter_key": (adapter_key or "").strip()
        or str(settings.get("adapter") or "xml"),
        "use_cache": bool(settings.get("use_cache", True)),
        "use_compiled_voice": bool(settings.get("use_compiled_voice", True)),
    }


def list_register_packs_payload(custom_dir: Optional[str] = None) -> Dict[str, Any]:
    packs = list_register_packs(custom_dir=custom_dir)
    custom_ids = list_custom_register_pack_ids(custom_dir=custom_dir)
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


def extract_personal_pack_payload(
    pack_name: str,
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
) -> Dict[str, Any]:
    """Extract a Personal Dialect Pack from 3–10 user sample posts and save it to `data/register_packs/`."""
    ws = _resolve_workspace(workspace_id)
    source_input: Any
    if samples:
        source_input = list(samples)
    elif file_path and file_path.strip():
        p = Path(file_path.strip()).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Sample file not found: {p}")
        if p.stat().st_size > INGEST_MAX_BYTES:
            raise ValueError(
                f"Sample file '{p.name}' exceeds {INGEST_MAX_BYTES // (1024 * 1024)} MiB limit."
            )
        source_input = p.read_text(encoding="utf-8")
    elif samples_text and samples_text.strip():
        source_input = samples_text
    else:
        raise ValueError("Provide samples, samples_text, or file_path with 3+ past posts.")

    active_lm = lm
    active_adapter = None
    if use_ai:
        cfg = _resolve_runtime_defaults(ws, model=model, adapter_key=adapter_key)
        active_lm = active_lm or create_isolated_lm(cfg["model"], use_cache=cfg["use_cache"])
        active_adapter = get_dspy_adapter(cfg["adapter_key"])

    result = extract_and_save_personal_pack(
        pack_name=pack_name,
        samples_or_raw_text=source_input,
        pack_id=pack_id,
        default_platform_id=default_platform_id,
        use_ai=use_ai,
        lm=active_lm,
        adapter=active_adapter,
        custom_dir=custom_dir,
        extractor_module=extractor_module,
    )

    bound_ws_id = ""
    if bind_workspace:
        upsert_workspace(
            ws.model_copy(
                update={
                    "default_register_pack": result.pack.id,
                    "default_dialect": result.pack.dialect,
                }
            )
        )
        bound_ws_id = ws.id

    payload = result.model_copy(update={"bound_workspace_id": bound_ws_id}).model_dump()
    return payload


def delete_custom_pack_payload(
    pack_id: str,
    custom_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete a user-created custom Register Pack JSON (bundled packs remain untouched)."""
    deleted = delete_custom_register_pack(pack_id, custom_dir=custom_dir)
    return {"id": pack_id, "deleted": deleted}


def get_glossary_payload(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    register_pack_id: Optional[str] = None,
    query_text: Optional[str] = None,
) -> Dict[str, Any]:
    ws = _resolve_workspace(workspace_id)
    pack_id = (
        (register_pack_id or "").strip()
        if register_pack_id is not None
        else (ws.default_register_pack or "").strip()
    )
    pack = get_register_pack(pack_id) if pack_id else None
    ws_entries = list_glossary(workspace_id=ws.id)
    merged = merge_glossary_entries(
        pack_entries=pack.glossary if pack else None,
        workspace_entries=ws_entries,
    )
    matched = match_glossary_entries(query_text, merged) if query_text else []
    return {
        "workspace_id": ws.id,
        "workspace_name": ws.name,
        "register_pack_id": pack.id if pack else "",
        "workspace_entries_count": len(ws_entries),
        "merged_entries_count": len(merged),
        "workspace_entries": [e.model_dump() for e in ws_entries],
        "merged_entries": [e.model_dump() for e in merged],
        "matched_entries": [e.model_dump() for e in matched],
        "matched_prompt_block": format_glossary_for_prompt(matched),
    }


def add_glossary_entry_payload(
    source: str,
    target: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    variants: Optional[Sequence[str]] = None,
    kind: str = "prefer_arabic",
    priority: int = 75,
) -> Dict[str, Any]:
    ws = _resolve_workspace(workspace_id)
    clean_source = (source or "").strip()
    clean_target = (target or "").strip()
    if not clean_source or not clean_target:
        raise ValueError("Both 'source' and 'target' are required for a glossary entry.")
    clean_kind = kind if kind in GLOSSARY_KINDS else "prefer_arabic"
    clean_variants = [str(v).strip() for v in (variants or []) if str(v).strip()]
    saved = upsert_glossary_entry(
        GlossaryEntry(
            workspace_id=ws.id,
            source=clean_source,
            target=clean_target,
            variants=clean_variants,
            kind=clean_kind,  # type: ignore[arg-type]
            priority=max(1, min(100, int(priority))),
        )
    )
    return saved.model_dump()


def delete_glossary_entry_payload(entry_id: int) -> Dict[str, Any]:
    deleted = delete_glossary_entry(int(entry_id))
    return {"id": int(entry_id), "deleted": deleted}


def list_workspaces_payload() -> Dict[str, Any]:
    ensure_database_migrated()
    workspaces = list_workspaces()
    return {
        "count": len(workspaces),
        "workspaces": [w.model_dump() for w in workspaces],
    }


def create_workspace_payload(
    name: str,
    active_platforms: Optional[Sequence[str]] = None,
    default_persona: str = DEFAULT_PERSONA_ID,
    default_dialect: str = DEFAULT_ARABIC_DIALECT,
    default_register_pack: str = DEFAULT_REGISTER_PACK_ID,
) -> Dict[str, Any]:
    ensure_database_migrated()
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Workspace name cannot be empty.")

    pack_id = (default_register_pack or "").strip()
    if pack_id and get_register_pack(pack_id) is None:
        raise ValueError(f"Register pack '{pack_id}' not found.")

    existing_ids = {w.id for w in list_workspaces()}
    ws_id = slugify_workspace_id(clean_name)
    base_id = ws_id
    suffix = 2
    while ws_id in existing_ids:
        ws_id = f"{base_id}_{suffix}"
        suffix += 1

    valid_platforms = [
        p for p in (active_platforms or DEFAULT_ACTIVE_PLATFORMS) if p in PLATFORM_PROFILES
    ] or list(DEFAULT_ACTIVE_PLATFORMS)

    created = upsert_workspace(
        Workspace(
            id=ws_id,
            name=clean_name,
            active_platforms=valid_platforms,
            default_persona=default_persona,
            default_dialect=default_dialect,
            default_register_pack=pack_id,
        )
    )
    return created.model_dump()


def get_fact_vault_payload(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> Dict[str, Any]:
    ws = _resolve_workspace(workspace_id)
    facts = list_facts(workspace_id=ws.id)
    prompt_block, banned = format_fact_vault_for_prompt(facts)
    return {
        "workspace_id": ws.id,
        "workspace_name": ws.name,
        "facts_count": len(facts),
        "banned_phrases": banned,
        "prompt_grounding": prompt_block,
        "facts": [f.model_dump() for f in facts],
    }


def add_fact_payload(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    category: str = "Product & Features",
    content: str = "",
    banned_phrases: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    ws = _resolve_workspace(workspace_id)
    clean_content = (content or "").strip()
    clean_banned = [str(p).strip() for p in (banned_phrases or []) if str(p).strip()]
    if not clean_content and not clean_banned:
        raise ValueError("Provide fact content or at least one banned phrase.")
    saved = upsert_fact(
        FactVaultEntry(
            workspace_id=ws.id,
            category=(category or "Product & Features").strip(),
            content=clean_content,
            banned_phrases=clean_banned,
        )
    )
    return saved.model_dump()


def _build_debug_context(
    *,
    platform_id: str,
    register_pack: Optional[RegisterPack],
    query_text: str,
    workspace_glossary: Sequence[GlossaryEntry],
    style_examples: Sequence[str],
    fact_vault_text: str,
    platform_context: str,
    warmth_level: str = "",
    platform_contexts_by_target: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Assemble transparent prompt-debug telemetry (for CLI --debug-prompt / --show-examples)."""
    from post_optimizer.core.register_packs import get_platform_register_shift

    merged_gl = merge_glossary_entries(
        pack_entries=register_pack.glossary if register_pack else None,
        workspace_entries=workspace_glossary,
    )
    matched_gl = match_glossary_entries(query_text, merged_gl) if query_text else []
    payload: Dict[str, Any] = {
        "register_pack_id": register_pack.id if register_pack else "",
        "register_pack_name": register_pack.name if register_pack else "",
        "warmth_level": warmth_level or (register_pack.warmth_level if register_pack else ""),
        "platform_shift": (
            get_platform_register_shift(register_pack, platform_id)
            if register_pack
            else ""
        ),
        "matched_glossary": [e.model_dump() for e in matched_gl],
        "style_examples": list(style_examples),
        "fact_vault_text": fact_vault_text,
        "platform_context": platform_context,
    }
    if platform_contexts_by_target is not None:
        payload["platform_contexts_by_target"] = dict(platform_contexts_by_target)
    return payload


def doctor_payload(
    live_check: bool = False,
    model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    check_network: bool = True,
    live_lm: Optional[dspy.LM] = None,
) -> Dict[str, Any]:
    """
    Isolated environment & runtime diagnostics (Python, DSPy, SQLite WAL, Register Packs,
    OPENROUTER_API_KEY source without leaking the secret, DNS/HTTPS reachability, optional live call).
    """
    checks: Dict[str, Dict[str, Any]] = {}

    checks["runtime"] = {
        "ok": True,
        "python_version": sys.version.split()[0],
        "dspy_version": str(getattr(dspy, "__version__", "unknown")),
    }

    try:
        ensure_database_migrated()
        db = get_database()
        journal_mode = db.get_journal_mode()
        schema_version = db.get_meta("schema_version") or "unknown"
        workspaces = db.list_workspaces()
        total_facts = sum(len(db.list_facts(w.id)) for w in workspaces)
        total_glossary = sum(len(db.list_glossary(w.id)) for w in workspaces)
        total_runs = sum(len(db.list_runs(w.id)) for w in workspaces)
        checks["database"] = {
            "ok": journal_mode == "wal",
            "db_path": db.db_path,
            "journal_mode": journal_mode,
            "schema_version": schema_version,
            "workspaces_count": len(workspaces),
            "facts_count": total_facts,
            "glossary_count": total_glossary,
            "runs_count": total_runs,
        }
    except Exception as exc:
        checks["database"] = {"ok": False, "error": str(exc)}

    try:
        packs = list_register_packs()
        checks["register_packs"] = {
            "ok": len(packs) >= 1,
            "count": len(packs),
            "pack_ids": [p.id for p in packs],
        }
    except Exception as exc:
        checks["register_packs"] = {"ok": False, "error": str(exc), "count": 0, "pack_ids": []}

    env_vals = dotenv_values(ENV_FILE) if ENV_FILE.exists() else {}
    file_key_present = bool((env_vals.get("OPENROUTER_API_KEY") or "").strip())
    env_key_present = bool((os.getenv("OPENROUTER_API_KEY") or "").strip())
    key_source = (
        "env_var"
        if env_key_present
        else ("env_file" if file_key_present else "missing")
    )
    key_ok = key_source != "missing"
    checks["api_key"] = {
        "ok": key_ok,
        "configured": key_ok,
        "source": key_source,
        "env_file_exists": ENV_FILE.exists(),
        "fingerprint": get_api_key_fingerprint() if key_ok else "missing",
    }

    if check_network:
        dns_ok = False
        dns_detail = ""
        try:
            infos = socket.getaddrinfo("openrouter.ai", 443)
            dns_ok = bool(infos)
            dns_detail = str(infos[0][4][0]) if infos else ""
        except OSError as exc:
            dns_detail = str(exc)

        https_ok = False
        https_status: Optional[int] = None
        https_detail = ""
        if dns_ok:
            req = urllib.request.Request(
                f"{OPENROUTER_API_BASE}/models",
                method="GET",
                headers={"User-Agent": "post-optimizer-doctor"},
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    https_status = int(getattr(resp, "status", 200))
                    https_ok = 200 <= https_status < 500
            except urllib.error.HTTPError as exc:
                https_status = int(exc.code)
                https_ok = 200 <= https_status < 500
                https_detail = str(exc.reason)
            except Exception as exc:
                https_detail = str(exc)
        checks["network"] = {
            "ok": dns_ok and https_ok,
            "dns_ok": dns_ok,
            "dns_detail": dns_detail,
            "https_ok": https_ok,
            "https_status": https_status,
            "https_detail": https_detail,
        }
    else:
        checks["network"] = {"ok": True, "skipped": True}

    if live_check:
        if not key_ok and live_lm is None:
            checks["live_call"] = {
                "ok": False,
                "error": "Skipped live call: OPENROUTER_API_KEY is missing.",
            }
        else:
            t0 = time.monotonic()
            try:
                settings = load_settings()
                target_model = (model or "").strip() or str(settings.get("selected_model"))
                target_adapter = (adapter_key or "").strip() or str(
                    settings.get("adapter") or "xml"
                )
                active_lm = live_lm or create_isolated_lm(target_model, use_cache=False)
                with dspy.context(lm=active_lm, adapter=get_dspy_adapter(target_adapter)):
                    resp = active_lm("Reply with strictly: OK")
                latency_ms = round((time.monotonic() - t0) * 1000, 1)
                preview = str(resp[0] if isinstance(resp, list) and resp else resp)[:60]
                checks["live_call"] = {
                    "ok": True,
                    "model": target_model,
                    "latency_ms": latency_ms,
                    "response_preview": preview,
                }
            except Exception as exc:
                checks["live_call"] = {
                    "ok": False,
                    "error": str(exc),
                    "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                }

    core_ok = (
        bool(checks["runtime"]["ok"])
        and bool(checks["database"]["ok"])
        and bool(checks["register_packs"]["ok"])
        and bool(checks["api_key"]["ok"])
    )
    network_ok = bool(checks["network"]["ok"]) if check_network else True
    live_ok = bool(checks["live_call"]["ok"]) if live_check else True
    return {
        "healthy": core_ok and network_ok and live_ok,
        "core_healthy": core_ok,
        "checks": checks,
    }


def validate_post_payload(
    content: Union[str, Sequence[str]],
    platform_id: str = DEFAULT_PLATFORM_ID,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    extra_banned_phrases: Optional[Sequence[str]] = None,
    register_pack_id: Optional[str] = None,
    warmth_level: Optional[str] = None,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic platform constraint + Fact Vault banned_phrases + Hybrid Drift Gate + AI-slop checker ($0)."""
    ws = _resolve_workspace(workspace_id)
    prof = get_platform_profile(platform_id)
    explicit_pack = (register_pack_id or "").strip() if register_pack_id is not None else ""
    if explicit_pack.lower() in ("none", "off"):
        resolved_pack_id = ""
    elif explicit_pack:
        resolved_pack_id = explicit_pack
    else:
        resolved_pack_id = (ws.default_register_pack or "").strip()
    active_pack = get_register_pack(resolved_pack_id) if resolved_pack_id else None
    if resolved_pack_id and active_pack is None and explicit_pack:
        raise ValueError(f"Register pack '{resolved_pack_id}' not found.")

    resolved_warmth = (warmth_level or "").strip()
    if resolved_warmth.lower() in ("none", "off", "auto"):
        resolved_warmth = ""
    elif resolved_warmth and resolved_warmth not in WARMTH_LEVEL_ORDER:
        raise ValueError(
            f"Invalid warmth_level '{resolved_warmth}'. Choose one of: {', '.join(WARMTH_LEVEL_ORDER)}."
        )
    resolved_lang = (language or "").strip() or None

    facts = list_facts(workspace_id=ws.id)
    _, ws_banned = format_fact_vault_for_prompt(facts)
    combined_banned = list(ws_banned)
    for phrase in extra_banned_phrases or []:
        p = str(phrase or "").strip()
        if p and p.lower() not in {b.lower() for b in combined_banned}:
            combined_banned.append(p)

    if prof.kind == "multi" or isinstance(content, (list, tuple)):
        parts = (
            [str(p) for p in content]
            if isinstance(content, (list, tuple))
            else [p.strip() for p in str(content).split("\n---\n") if p.strip()]
        )
        per_item = prof.max_chars - 7 if prof.id == "x_thread" else prof.max_chars
        val = PostValidator.validate_multi(
            parts,
            platform=prof,
            custom_max_chars=per_item,
            banned_phrases=combined_banned,
            register_pack=active_pack,
            warmth_level=resolved_warmth or None,
            language=resolved_lang,
        )
        joined = "\n\n".join(parts)
    else:
        text = str(content or "")
        val = PostValidator.validate_single(
            text,
            platform=prof,
            banned_phrases=combined_banned,
            register_pack=active_pack,
            warmth_level=resolved_warmth or None,
            language=resolved_lang,
        )
        joined = text

    drift_report = evaluate_drift(
        joined,
        register_pack=active_pack,
        warmth_level=resolved_warmth or None,
        language=resolved_lang,
    )
    return {
        "platform_id": prof.id,
        "workspace_id": ws.id,
        "register_pack_id": active_pack.id if active_pack else "",
        "is_valid": val.is_valid,
        "effective_length": val.effective_length,
        "max_chars": val.max_chars,
        "errors": val.errors,
        "warnings": val.warnings,
        "banned_phrases_found": find_banned_phrases(joined, combined_banned),
        "ai_slop_found": detect_ai_slop(joined),
        "drift_report": drift_report.model_dump(),
    }


def ingest_source_payload(
    url: Optional[str] = None,
    file_path: Optional[str] = None,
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
) -> Dict[str, Any]:
    """Ingest a URL, local file (.md/.txt/.pdf), or raw Obsidian/Markdown text and optionally save facts."""
    ws = _resolve_workspace(workspace_id)
    result: IngestResult

    if url and url.strip():
        result = ingest_url(url.strip(), http_get=http_get, resolver=resolver)
    elif file_path and file_path.strip():
        p = Path(file_path.strip()).expanduser()
        if not p.is_file():
            raise IngestError(f"File not found: {p}")
        if p.stat().st_size > INGEST_MAX_BYTES:
            raise IngestError(
                f"File '{p.name}' exceeds {INGEST_MAX_BYTES // (1024 * 1024)} MiB limit."
            )
        result = ingest_uploaded_file(p.name, p.read_bytes())
    elif markdown_text and markdown_text.strip():
        result = ingest_markdown_text(markdown_text, filename=filename or "note.md")
    else:
        raise IngestError("Provide one of: url, file_path, or markdown_text.")

    if enrich_with_ai:
        cfg = _resolve_runtime_defaults(ws, model=model, adapter_key=adapter_key)
        active_lm = lm or create_isolated_lm(cfg["model"], use_cache=cfg["use_cache"])
        result = enrich_ingest_with_lm(
            result,
            lm=active_lm,
            adapter=get_dspy_adapter(cfg["adapter_key"]),
        )

    saved_count = 0
    if save_to_vault and result.extracted_facts:
        existing = {
            (f.category, f.content.strip().lower())
            for f in list_facts(workspace_id=ws.id)
        }
        for cand in result.extracted_facts:
            key = (cand.category, cand.content.strip().lower())
            if key not in existing:
                upsert_fact(
                    FactVaultEntry(
                        workspace_id=ws.id,
                        category=cand.category,
                        content=cand.content.strip(),
                        banned_phrases=[],
                    )
                )
                existing.add(key)
                saved_count += 1

    payload = result.model_dump()
    payload["workspace_id"] = ws.id
    payload["saved_to_vault_count"] = saved_count
    return payload


def _prepare_style_and_voice(
    workspace: Workspace,
    platform_id: str,
    query_text: str,
    voice_strategy: str,
    use_compiled_voice: bool,
    extra_style_examples: Optional[Sequence[str]] = None,
    register_pack: Optional[RegisterPack] = None,
) -> Tuple[List[str], bool]:
    style_examples = [
        str(ex).strip() for ex in (extra_style_examples or []) if str(ex).strip()
    ]
    if voice_strategy in ("dynamic_few_shot", "hybrid"):
        history = load_optimization_history(workspace_id=workspace.id)
        dyn = retrieve_dynamic_few_shot_winners(
            query_text=query_text,
            history_records=history,
            platform_id=platform_id,
            top_k=3,
            register_pack=register_pack,
        )
        style_examples = dyn + style_examples

    profile_info = get_profile_info(platform_id, workspace_id=workspace.id)
    use_gepa = (
        use_compiled_voice
        and profile_info.exists
        and voice_strategy in ("gepa", "hybrid")
    )
    return style_examples, use_gepa


def generate_post_payload(
    input_text: str,
    platform_id: Optional[str] = None,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    persona_id: Optional[str] = None,
    language: Optional[str] = None,
    arabic_dialect: Optional[str] = None,
    register_pack_id: Optional[str] = None,
    warmth_level: Optional[str] = None,
    strategy: str = "pairwise",
    voice_strategy: Optional[str] = None,
    polish_draft: bool = False,
    target_parts: int = 5,
    iterations: int = 3,
    patience: int = 2,
    model: Optional[str] = None,
    evaluator_model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    style_examples: Optional[Sequence[str]] = None,
    save_run: bool = True,
    generator_lm: Optional[dspy.LM] = None,
    evaluator_lm: Optional[dspy.LM] = None,
    optimizer_override: Optional[Any] = None,
    include_debug: bool = False,
) -> Dict[str, Any]:
    """Generate/optimize a platform-native post headlessly with Workspace Fact Vault, Register Pack & Voice."""
    idea = (input_text or "").strip()
    if not idea:
        raise ValueError("input_text cannot be empty.")

    ws = _resolve_workspace(workspace_id)
    cfg = _resolve_runtime_defaults(
        ws,
        platform_id=platform_id,
        persona_id=persona_id,
        language=language,
        arabic_dialect=arabic_dialect,
        register_pack_id=register_pack_id,
        warmth_level=warmth_level,
        voice_strategy=voice_strategy,
        model=model,
        evaluator_model=evaluator_model,
        adapter_key=adapter_key,
    )
    prof = cfg["platform"]
    persona = cfg["persona"]
    active_pack: Optional[RegisterPack] = cfg["register_pack"]
    facts = list_facts(workspace_id=ws.id)
    ws_glossary = list_glossary(workspace_id=ws.id)
    fact_vault_text, banned_phrases = format_fact_vault_for_prompt(facts)
    platform_ctx = build_platform_context_note(
        prof,
        persona,
        language=cfg["language"],
        arabic_dialect=cfg["arabic_dialect"],
        fact_vault_text=fact_vault_text,
        register_pack=active_pack,
        input_text=idea,
        workspace_glossary=ws_glossary,
        warmth_level=cfg["warmth_level"],
    )
    rubrics = load_all_platform_categories(workspace_id=ws.id)
    categories = rubrics.get(prof.id, prof.default_categories)
    merged_style, use_gepa = _prepare_style_and_voice(
        workspace=ws,
        platform_id=prof.id,
        query_text=idea,
        voice_strategy=cfg["voice_strategy"],
        use_compiled_voice=cfg["use_compiled_voice"],
        extra_style_examples=style_examples,
        register_pack=active_pack,
    )

    adapter = get_dspy_adapter(cfg["adapter_key"])
    gen_lm = generator_lm or create_isolated_lm(cfg["model"], use_cache=cfg["use_cache"])
    eval_lm = evaluator_lm or create_evaluator_lm(
        cfg["evaluator_model"], use_cache=cfg["use_cache"]
    )

    compiled_loaded = False
    best_content: Union[str, List[str]] = ""
    best_score = 0.0
    iterations_run = 1
    candidates: List[Dict[str, str]] = []
    matchups: List[Dict[str, Any]] = []
    usage_dict: Dict[str, Any] = {}
    total_tokens = 0
    cost_usd = 0.0

    if optimizer_override is not None:
        if hasattr(optimizer_override, "run"):
            res = optimizer_override.run(idea)
            best_content = res.best_content
            best_score = (
                round(res.evaluation.weighted_score(), 2) if res.evaluation else 0.0
            )
            candidates = list(res.candidates or [])
            matchups = [m.model_dump() for m in (res.matchups or [])]
            usage_dict = res.usage.model_dump()
            total_tokens = res.usage.total_tokens
            cost_usd = res.usage.cost_usd
        else:
            last_step = None
            agg_usage = TokenUsage()
            for step in optimizer_override.optimize(idea):
                last_step = step
                agg_usage = agg_usage + step.step_usage
            usage_dict = agg_usage.model_dump()
            total_tokens = agg_usage.total_tokens
            cost_usd = agg_usage.cost_usd
            if last_step is not None:
                best_content = last_step.best_content
                best_score = round(last_step.evaluation.weighted_score(), 2)
                iterations_run = last_step.iteration
    elif prof.kind == "multi":
        drafter = ThreadDrafterModule(platform=prof)
        refiner = SurgicalTweetRefinerModule(platform=prof)
        explorer = ParallelAngleExplorerModule()
        if use_gepa:
            d_ok = apply_compiled_profile_to_module(drafter, prof.id, workspace_id=ws.id)
            r_ok = apply_compiled_profile_to_module(refiner, prof.id, workspace_id=ws.id)
            e_ok = apply_compiled_profile_to_module(explorer, prof.id, workspace_id=ws.id)
            compiled_loaded = d_ok or r_ok or e_ok
        opt = SurgicalThreadOptimizer(
            outliner=ThreadOutlineModule(),
            drafter=drafter,
            refiner=refiner,
            evaluator=ThreadEvaluatorModule(),
            categories=categories,
            generator_lm=gen_lm,
            evaluator_lm=eval_lm,
            platform=prof,
            platform_context=platform_ctx,
            adapter=adapter,
            angle_explorer=explorer,
            target_length=target_parts,
            max_iterations=iterations,
            patience=patience,
            style_examples=merged_style,
            enable_streaming=False,
            banned_phrases=banned_phrases,
            register_pack=active_pack,
            warmth_level=cfg["warmth_level"],
            language=cfg["language"],
        )
        last_step = None
        agg_usage = TokenUsage()
        for step in opt.optimize(idea):
            last_step = step
            agg_usage = agg_usage + step.step_usage
        usage_dict = agg_usage.model_dump()
        total_tokens = agg_usage.total_tokens
        cost_usd = agg_usage.cost_usd
        if last_step is not None:
            best_content = last_step.best_content
            best_score = round(last_step.evaluation.weighted_score(), 2)
            iterations_run = last_step.iteration
    elif strategy == "hill_climbing":
        gen_mod = TweetGeneratorModule(platform=prof)
        explorer = ParallelAngleExplorerModule()
        if use_gepa:
            g_ok = apply_compiled_profile_to_module(gen_mod, prof.id, workspace_id=ws.id)
            e_ok = apply_compiled_profile_to_module(explorer, prof.id, workspace_id=ws.id)
            compiled_loaded = g_ok or e_ok
        opt = HillClimbingOptimizer(
            generator=gen_mod,
            evaluator=TweetEvaluatorModule(),
            categories=categories,
            generator_lm=gen_lm,
            evaluator_lm=eval_lm,
            platform=prof,
            platform_context=platform_ctx,
            adapter=adapter,
            angle_explorer=explorer,
            max_iterations=iterations,
            patience=patience,
            style_examples=merged_style,
            enable_streaming=False,
            polish_draft=polish_draft,
            banned_phrases=banned_phrases,
            register_pack=active_pack,
            warmth_level=cfg["warmth_level"],
            language=cfg["language"],
        )
        last_step = None
        agg_usage = TokenUsage()
        for step in opt.optimize(idea):
            last_step = step
            agg_usage = agg_usage + step.step_usage
        usage_dict = agg_usage.model_dump()
        total_tokens = agg_usage.total_tokens
        cost_usd = agg_usage.cost_usd
        if last_step is not None:
            best_content = last_step.best_content
            best_score = round(last_step.evaluation.weighted_score(), 2)
            iterations_run = last_step.iteration
    else:
        explorer = ParallelAngleExplorerModule()
        if use_gepa:
            compiled_loaded = apply_compiled_profile_to_module(
                explorer, prof.id, workspace_id=ws.id
            )
        pw = PairwiseTournamentOptimizer(
            angle_explorer=explorer,
            pairwise_judge=PairwiseJudgeModule(),
            evaluator=TweetEvaluatorModule(),
            categories=categories,
            generator_lm=gen_lm,
            evaluator_lm=eval_lm,
            platform=prof,
            platform_context=platform_ctx,
            adapter=adapter,
            style_examples=merged_style,
            polish_draft=polish_draft,
            banned_phrases=banned_phrases,
            register_pack=active_pack,
            warmth_level=cfg["warmth_level"],
            language=cfg["language"],
        )
        res = pw.run(idea)
        best_content = res.best_content
        best_score = (
            round(res.evaluation.weighted_score(), 2) if res.evaluation else 0.0
        )
        candidates = list(res.candidates or [])
        matchups = [m.model_dump() for m in (res.matchups or [])]
        usage_dict = res.usage.model_dump()
        total_tokens = res.usage.total_tokens
        cost_usd = res.usage.cost_usd

    run_id: Optional[int] = None
    if save_run and best_content:
        rec = OptimizationRecord(
            workspace_id=ws.id,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            mode="thread" if prof.kind == "multi" else "single",
            platform_id=prof.id,
            input_text=idea,
            best_output=best_content,
            best_score=best_score,
            iterations_run=iterations_run,
            generator_model=cfg["model"],
            evaluator_model=cfg["evaluator_model"],
            categories=[c.name for c in categories],
            total_tokens=total_tokens,
            cost_usd=round(cost_usd, 6),
            adapter_used=cfg["adapter_key"],
            used_compiled_voice=compiled_loaded,
        )
        existing_runs = load_optimization_history(workspace_id=ws.id)
        persisted = save_optimization_history(
            [rec] + existing_runs, workspace_id=ws.id
        )
        if persisted:
            run_id = persisted[0].id

    joined_for_slop = (
        "\n\n".join(best_content)
        if isinstance(best_content, list)
        else str(best_content)
    )
    drift_report = evaluate_drift(
        joined_for_slop,
        register_pack=active_pack,
        warmth_level=cfg["warmth_level"],
        language=cfg["language"],
    )
    payload: Dict[str, Any] = {
        "run_id": run_id,
        "workspace_id": ws.id,
        "platform_id": prof.id,
        "register_pack_id": cfg["register_pack_id"],
        "warmth_level": cfg["warmth_level"] or (active_pack.warmth_level if active_pack else ""),
        "kind": prof.kind,
        "best_content": best_content,
        "best_score": best_score,
        "candidates": candidates,
        "matchups": matchups,
        "ai_slop_found": detect_ai_slop(joined_for_slop),
        "drift_report": drift_report.model_dump(),
        "used_compiled_voice": compiled_loaded,
        "voice_strategy": cfg["voice_strategy"],
        "total_tokens": total_tokens,
        "cost_usd": round(cost_usd, 6),
        "usage": usage_dict,
    }
    if include_debug:
        payload["debug_context"] = _build_debug_context(
            platform_id=prof.id,
            register_pack=active_pack,
            query_text=idea,
            workspace_glossary=ws_glossary,
            style_examples=merged_style,
            fact_vault_text=fact_vault_text,
            platform_context=platform_ctx,
            warmth_level=cfg["warmth_level"],
        )
    return payload


def generate_campaign_payload(
    source_brief: str,
    platform_id: Optional[str] = None,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    angle_ids: Optional[Sequence[str]] = None,
    persona_id: Optional[str] = None,
    language: Optional[str] = None,
    arabic_dialect: Optional[str] = None,
    register_pack_id: Optional[str] = None,
    warmth_level: Optional[str] = None,
    voice_strategy: Optional[str] = None,
    target_parts: int = 5,
    model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    generator_lm: Optional[dspy.LM] = None,
    campaign_module: Optional[MultiAngleCampaignGeneratorModule] = None,
    include_debug: bool = False,
) -> Dict[str, Any]:
    """Generate a 3–5 angle weekly campaign headlessly and return structured JSON + Markdown."""
    brief = (source_brief or "").strip()
    if not brief:
        raise ValueError("source_brief cannot be empty.")

    ws = _resolve_workspace(workspace_id)
    cfg = _resolve_runtime_defaults(
        ws,
        platform_id=platform_id,
        persona_id=persona_id,
        language=language,
        arabic_dialect=arabic_dialect,
        register_pack_id=register_pack_id,
        warmth_level=warmth_level,
        voice_strategy=voice_strategy,
        model=model,
        adapter_key=adapter_key,
    )
    prof = cfg["platform"]
    persona = cfg["persona"]
    active_pack: Optional[RegisterPack] = cfg["register_pack"]
    facts = list_facts(workspace_id=ws.id)
    ws_glossary = list_glossary(workspace_id=ws.id)
    fact_vault_text, banned_phrases = format_fact_vault_for_prompt(facts)
    merged_style, use_gepa = _prepare_style_and_voice(
        workspace=ws,
        platform_id=prof.id,
        query_text=brief,
        voice_strategy=cfg["voice_strategy"],
        use_compiled_voice=cfg["use_compiled_voice"],
        register_pack=active_pack,
    )

    mod = campaign_module or MultiAngleCampaignGeneratorModule()
    if use_gepa:
        apply_compiled_profile_to_module(mod, prof.id, workspace_id=ws.id)

    gen_lm = generator_lm or create_isolated_lm(cfg["model"], use_cache=cfg["use_cache"])
    adapter = get_dspy_adapter(cfg["adapter_key"])

    with dspy.context(lm=gen_lm, adapter=adapter, track_usage=True):
        plan = mod(
            source_brief=brief,
            platform=prof,
            persona=persona,
            angle_ids=angle_ids or list(DEFAULT_CAMPAIGN_ANGLE_IDS),
            language=cfg["language"],
            arabic_dialect=cfg["arabic_dialect"],
            style_examples=merged_style,
            fact_vault_text=fact_vault_text,
            banned_phrases=banned_phrases,
            target_parts=target_parts,
            register_pack=active_pack,
            workspace_glossary=ws_glossary,
            warmth_level=cfg["warmth_level"],
        )

    payload = plan.model_dump()
    payload["workspace_id"] = ws.id
    payload["register_pack_id"] = cfg["register_pack_id"]
    payload["warmth_level"] = cfg["warmth_level"] or (active_pack.warmth_level if active_pack else "")
    payload["markdown"] = export_campaign_markdown(plan)
    if include_debug:
        camp_ctx = build_platform_context_note(
            prof,
            persona,
            language=cfg["language"],
            arabic_dialect=cfg["arabic_dialect"],
            fact_vault_text=fact_vault_text,
            register_pack=active_pack,
            input_text=brief,
            workspace_glossary=ws_glossary,
            warmth_level=cfg["warmth_level"],
        )
        payload["debug_context"] = _build_debug_context(
            platform_id=prof.id,
            register_pack=active_pack,
            query_text=brief,
            workspace_glossary=ws_glossary,
            style_examples=merged_style,
            fact_vault_text=fact_vault_text,
            platform_context=camp_ctx,
            warmth_level=cfg["warmth_level"],
        )
    return payload


def cascade_repurpose_payload(
    anchor_content: Union[str, List[str]],
    source_platform_id: str,
    target_platform_ids: Sequence[str],
    original_concept: str = "",
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    persona_id: Optional[str] = None,
    language: Optional[str] = None,
    arabic_dialect: Optional[str] = None,
    register_pack_id: Optional[str] = None,
    warmth_level: Optional[str] = None,
    voice_strategy: Optional[str] = None,
    target_parts: int = 5,
    model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    generator_lm: Optional[dspy.LM] = None,
    repurposer_module: Optional[CascadeRepurposerModule] = None,
    include_debug: bool = False,
) -> Dict[str, Any]:
    """Repurpose an Anchor post into multiple target platforms concurrently with Fact Vault & Register Pack gating."""
    ws = _resolve_workspace(workspace_id)
    cfg = _resolve_runtime_defaults(
        ws,
        platform_id=source_platform_id,
        persona_id=persona_id,
        language=language,
        arabic_dialect=arabic_dialect,
        register_pack_id=register_pack_id,
        warmth_level=warmth_level,
        voice_strategy=voice_strategy,
        model=model,
        adapter_key=adapter_key,
    )
    src_prof = get_platform_profile(source_platform_id)
    targets = [
        pid
        for pid in target_platform_ids
        if pid in PLATFORM_PROFILES and pid != src_prof.id
    ]
    if not targets:
        raise ValueError("Provide at least one valid target platform distinct from source_platform_id.")

    active_pack: Optional[RegisterPack] = cfg["register_pack"]
    facts = list_facts(workspace_id=ws.id)
    ws_glossary = list_glossary(workspace_id=ws.id)
    fact_vault_text, banned_phrases = format_fact_vault_for_prompt(facts)
    concept = (original_concept or "").strip() or (
        "\n\n".join(anchor_content)
        if isinstance(anchor_content, list)
        else str(anchor_content)
    )
    merged_style, _ = _prepare_style_and_voice(
        workspace=ws,
        platform_id=targets[0] if len(targets) == 1 else src_prof.id,
        query_text=concept,
        voice_strategy=cfg["voice_strategy"],
        use_compiled_voice=cfg["use_compiled_voice"],
        register_pack=active_pack,
    )

    gen_lm = generator_lm or create_isolated_lm(cfg["model"], use_cache=cfg["use_cache"])
    adapter = get_dspy_adapter(cfg["adapter_key"])
    mod = repurposer_module or CascadeRepurposerModule()

    snap = snapshot_lm_history(gen_lm)
    with dspy.context(lm=gen_lm, adapter=adapter, track_usage=True):
        drafts = mod(
            original_concept=concept,
            source_platform=src_prof,
            anchor_content=anchor_content,
            target_platform_ids=targets,
            persona=cfg["persona"],
            language=cfg["language"],
            arabic_dialect=cfg["arabic_dialect"],
            style_examples=merged_style,
            target_parts=target_parts,
            fact_vault_text=fact_vault_text,
            banned_phrases=banned_phrases,
            register_pack=active_pack,
            workspace_glossary=ws_glossary,
            warmth_level=cfg["warmth_level"],
        )
    usage = collect_lm_history_usage(snap, gen_lm, fallback_usage=mod.last_usage)

    result_payload: Dict[str, Any] = {
        "workspace_id": ws.id,
        "source_platform_id": src_prof.id,
        "register_pack_id": cfg["register_pack_id"],
        "warmth_level": cfg["warmth_level"] or (active_pack.warmth_level if active_pack else ""),
        "drafts": [d.model_dump() for d in drafts],
        "usage": usage.model_dump(),
    }
    if include_debug:
        anchor_str = (
            "\n\n".join(anchor_content)
            if isinstance(anchor_content, list)
            else str(anchor_content)
        )
        query_ctx = f"{concept}\n{anchor_str}".strip()
        per_target_ctx = {
            pid: build_platform_context_note(
                get_platform_profile(pid),
                cfg["persona"],
                language=cfg["language"],
                arabic_dialect=cfg["arabic_dialect"],
                fact_vault_text=fact_vault_text,
                register_pack=active_pack,
                input_text=query_ctx,
                workspace_glossary=ws_glossary,
                warmth_level=cfg["warmth_level"],
            )
            for pid in targets
        }
        result_payload["debug_context"] = _build_debug_context(
            platform_id=src_prof.id,
            register_pack=active_pack,
            query_text=query_ctx,
            workspace_glossary=ws_glossary,
            style_examples=merged_style,
            fact_vault_text=fact_vault_text,
            platform_context="\n\n".join(
                f"--- {pid} ---\n{txt}" for pid, txt in per_target_ctx.items()
            ),
            warmth_level=cfg["warmth_level"],
            platform_contexts_by_target=per_target_ctx,
        )
    return result_payload


def export_all_payload() -> str:
    ensure_database_migrated()
    return export_database_json()
