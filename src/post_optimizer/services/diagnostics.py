"""Isolated environment & runtime diagnostics service (`doctor`, zero direct socket/urllib)."""

import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import dspy
from dotenv import dotenv_values
from pydantic import BaseModel

from post_optimizer.config.container import AppContainer
from post_optimizer.constants import ENV_FILE
from post_optimizer.lm_factory import fingerprint_api_key
from post_optimizer.services.workspaces import resolve_container


class DoctorReport(BaseModel):
    """Structured health report returned by `run_doctor`."""

    healthy: bool
    core_healthy: bool
    checks: Dict[str, Dict[str, Any]]


def get_storage_status(
    *,
    container: Optional[AppContainer] = None,
) -> Dict[str, str]:
    """Return non-sensitive SQLite filename and journal mode for UI diagnostics."""
    c = resolve_container(container)
    return {
        "db_filename": Path(c.db.db_path).name,
        "journal_mode": c.db.get_journal_mode(),
    }


def run_doctor(
    *,
    live_check: bool = False,
    model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    check_network: bool = True,
    live_lm: Optional[dspy.LM] = None,
    env_file: Optional[Path] = None,
    lm_factory: Optional[Callable[..., dspy.LM]] = None,
    container: Optional[AppContainer] = None,
) -> DoctorReport:
    """
    Run environment and runtime diagnostics (Python, DSPy, SQLite WAL, Register Packs,
    API key source without leaking secrets, OpenRouter reachability, optional live call).
    """
    checks: Dict[str, Dict[str, Any]] = {}

    checks["runtime"] = {
        "ok": True,
        "python_version": sys.version.split()[0],
        "dspy_version": str(getattr(dspy, "__version__", "unknown")),
    }

    c: Optional[AppContainer] = None
    container_err: Optional[Exception] = None
    try:
        c = resolve_container(container)
    except Exception as exc:
        container_err = exc

    def _require_container() -> AppContainer:
        if c is None:
            raise container_err or RuntimeError("Container resolution failed")
        return c

    try:
        active_c = _require_container()
        db = active_c.db
        journal_mode = db.get_journal_mode()
        schema_version = db.get_meta("schema_version") or "unknown"
        workspaces = active_c.workspaces.list_workspaces()
        total_facts = sum(len(active_c.knowledge.list_facts(w.id)) for w in workspaces)
        total_glossary = sum(
            len(active_c.knowledge.list_glossary(w.id)) for w in workspaces
        )
        total_runs = sum(len(active_c.runs.list_runs(w.id)) for w in workspaces)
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
        packs = _require_container().register_packs.list_packs()
        checks["register_packs"] = {
            "ok": len(packs) >= 1,
            "count": len(packs),
            "pack_ids": [p.id for p in packs],
        }
    except Exception as exc:
        checks["register_packs"] = {
            "ok": False,
            "error": str(exc),
            "count": 0,
            "pack_ids": [],
        }

    target_env = Path(env_file) if env_file is not None else ENV_FILE
    env_vals = dotenv_values(target_env) if target_env.exists() else {}
    file_key = (env_vals.get("OPENROUTER_API_KEY") or "").strip()
    env_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    effective_key = env_key or file_key
    key_source = "env_var" if env_key else ("env_file" if file_key else "missing")
    key_ok = bool(effective_key)
    fingerprint = fingerprint_api_key(effective_key)
    checks["api_key"] = {
        "ok": key_ok,
        "configured": key_ok,
        "source": key_source,
        "env_file_exists": target_env.exists(),
        "fingerprint": fingerprint,
    }

    if check_network:
        try:
            checks["network"] = _require_container().check_openrouter(timeout=5)
        except Exception as exc:
            checks["network"] = {"ok": False, "error": str(exc)}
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
                active_c = _require_container()
                settings = active_c.settings_rubrics.load_settings()
                target_model = (model or "").strip() or str(
                    settings.get("selected_model")
                )
                target_adapter = (adapter_key or "").strip() or str(
                    settings.get("adapter") or "xml"
                )
                create_lm = lm_factory or active_c.create_lm
                active_lm = live_lm or create_lm(target_model, use_cache=False)
                with dspy.context(
                    lm=active_lm, adapter=active_c.get_adapter(target_adapter)
                ):
                    resp = active_lm("Reply with strictly: OK")
                latency_ms = round((time.monotonic() - t0) * 1000, 1)
                preview = str(
                    resp[0] if isinstance(resp, list) and resp else resp
                )[:60]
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
    return DoctorReport(
        healthy=core_ok and network_ok and live_ok,
        core_healthy=core_ok,
        checks=checks,
    )
