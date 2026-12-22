"""
Automatic one-time safe migration from legacy `data/*.json` files to SQLite (WAL).
- Always creates a verified timestamped backup BEFORE writing to SQLite.
- Runs idempotently (records `json_migrated_at` in `schema_meta`).
- Pure Python (zero Streamlit dependency); runnable directly via `python -m post_optimizer.migrations`.
"""

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from post_optimizer.constants import (
    BACKUP_DIR,
    COMPILED_PROFILES_DIR,
    DATA_DIR,
    DB_FILE,
    DEFAULT_ACTIVE_PLATFORMS,
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_PERSONA_ID,
    DEFAULT_WORKSPACE_ID,
    DEFAULT_WORKSPACE_NAME,
    PROFILE_FILENAMES,
)
from post_optimizer.db import Database, _db_file_sig
from post_optimizer.models import MigrationReport, VoiceProfileRecord, Workspace
from post_optimizer.storage import (
    load_all_platform_categories,
    load_input_history,
    load_optimization_history,
    load_settings,
)

logger = logging.getLogger(__name__)

_MIGRATED_DB_CACHE: Dict[Tuple[str, str], Tuple[Tuple[int, int, int], Optional[str]]] = {}


def reset_migration_cache() -> None:
    """Clear in-memory migration memoization (useful for tests)."""
    _MIGRATED_DB_CACHE.clear()

_LEGACY_JSON_NAMES = (
    "settings.json",
    "platform_categories.json",
    "categories.json",
    "thread_categories.json",
    "input_history.json",
    "optimization_history.json",
)


def _create_verified_backup(
    data_dir: Path,
    backup_root: Path,
    profiles_dir: Optional[Path] = None,
) -> tuple[Optional[Path], List[str]]:
    """Copy all existing legacy JSON files into a timestamped backup directory and verify sizes."""
    sources: List[tuple[Path, str]] = []
    for filename in _LEGACY_JSON_NAMES:
        src = data_dir / filename
        if src.is_file():
            sources.append((src, filename))

    if profiles_dir and profiles_dir.is_dir():
        for pfile in sorted(profiles_dir.glob("*.json")):
            if pfile.is_file():
                sources.append((pfile, f"compiled_profiles/{pfile.name}"))

    if not sources:
        return None, []

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest_dir = backup_root / f"pre_sqlite_migration_{stamp}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    backed_up: List[str] = []
    for src, rel_name in sources:
        dst = dest_dir / rel_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
            raise RuntimeError(
                f"Backup verification failed for {src} -> {dst}"
            )
        backed_up.append(rel_name)

    return dest_dir, backed_up


def _discover_compiled_profiles(
    profiles_dir: Path,
    default_dialect: str,
    warnings: List[str],
) -> List[VoiceProfileRecord]:
    if not profiles_dir.is_dir():
        return []

    filename_to_pid = {
        fname: pid
        for pid, fname in PROFILE_FILENAMES.items()
        if pid not in ("single", "thread")
    }
    discovered: List[VoiceProfileRecord] = []

    for json_file in sorted(profiles_dir.glob("*_voice.json")):
        if json_file.name.endswith(".meta.json"):
            continue
        pid = filename_to_pid.get(
            json_file.name, json_file.name.removesuffix("_voice.json")
        )
        meta_file = json_file.with_suffix(".meta.json")
        meta = {}
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception as exc:
                warnings.append(f"Could not parse {meta_file.name}: {exc}")

        val_metrics = {
            k: meta[k]
            for k in (
                "baseline_val_score",
                "best_val_score",
                "candidates_explored",
                "budget_calls",
                "reflection_model",
                "generator_model",
                "adapter_used",
            )
            if k in meta and meta[k] is not None
        }
        discovered.append(
            VoiceProfileRecord(
                workspace_id=DEFAULT_WORKSPACE_ID,
                platform_id=pid,
                dialect=str(meta.get("dialect") or default_dialect),
                strategy=str(meta.get("strategy") or "gepa"),
                artifact_path=str(json_file),
                val_metrics=val_metrics,
                trained_on_count=int(meta.get("num_examples") or 0),
                updated_at=str(meta.get("saved_at") or ""),
            )
        )
    return discovered


def migrate_json_to_sqlite(
    db_path: str = DB_FILE,
    data_dir: Optional[Path] = None,
    backup_root: Optional[Path] = None,
    profiles_dir: Optional[Path] = None,
    force: bool = False,
) -> MigrationReport:
    """
    One-time atomic migration from legacy JSON files into SQLite (WAL).
    Creates a verified backup first, then migrates settings, rubrics, input history,
    optimization history, and compiled voice profile metadata without losing any valid record.
    """
    resolved_data_dir = Path(data_dir) if data_dir is not None else Path(DATA_DIR)
    resolved_backup_root = (
        Path(backup_root)
        if backup_root is not None
        else (resolved_data_dir / "backups" if data_dir is not None else Path(BACKUP_DIR))
    )
    resolved_profiles_dir = (
        Path(profiles_dir)
        if profiles_dir is not None
        else (
            resolved_data_dir / "compiled_profiles"
            if data_dir is not None
            else Path(COMPILED_PROFILES_DIR)
        )
    )

    resolved_db_key = (str(Path(db_path).resolve()), str(resolved_data_dir.resolve()))
    if not force:
        cached = _MIGRATED_DB_CACHE.get(resolved_db_key)
        if cached is not None:
            cached_sig, cached_backup_dir = cached
            current_sig = _db_file_sig(str(db_path))
            if current_sig is not None and current_sig == cached_sig:
                return MigrationReport(
                    migrated=False,
                    already_migrated=True,
                    db_path=str(db_path),
                    backup_dir=cached_backup_dir,
                )

    db = Database(db_path=db_path)

    if not force and db.get_meta("json_migrated_at") is not None:
        existing_backup = db.get_meta("json_backup_dir")
        sig_now = _db_file_sig(str(db_path))
        if sig_now is not None:
            _MIGRATED_DB_CACHE[resolved_db_key] = (sig_now, existing_backup)
        return MigrationReport(
            migrated=False,
            already_migrated=True,
            db_path=str(db_path),
            backup_dir=existing_backup,
        )

    warnings: List[str] = []
    backup_dir, backed_up_files = _create_verified_backup(
        data_dir=resolved_data_dir,
        backup_root=resolved_backup_root,
        profiles_dir=resolved_profiles_dir,
    )

    settings_path = resolved_data_dir / "settings.json"
    platform_cats_path = resolved_data_dir / "platform_categories.json"
    legacy_cats_path = resolved_data_dir / "categories.json"
    legacy_thread_cats_path = resolved_data_dir / "thread_categories.json"
    input_history_path = resolved_data_dir / "input_history.json"
    opt_history_path = resolved_data_dir / "optimization_history.json"

    # 1. Settings & Default Workspace
    if settings_path.is_file():
        settings = load_settings(settings_file=str(settings_path))
    else:
        settings = db.load_settings()

    settings["active_workspace_id"] = DEFAULT_WORKSPACE_ID
    db.save_settings(settings)

    default_ws = Workspace(
        id=DEFAULT_WORKSPACE_ID,
        name=DEFAULT_WORKSPACE_NAME,
        active_platforms=list(
            settings.get("active_platforms", DEFAULT_ACTIVE_PLATFORMS)
        ),
        default_persona=str(settings.get("persona_id", DEFAULT_PERSONA_ID)),
        default_dialect=str(settings.get("arabic_dialect", DEFAULT_ARABIC_DIALECT)),
    )
    db.upsert_workspace(default_ws)

    # 2. Platform Rubrics
    rubrics = load_all_platform_categories(
        platform_categories_file=str(platform_cats_path),
        legacy_single_file=str(legacy_cats_path),
        legacy_thread_file=str(legacy_thread_cats_path),
    )
    db.save_platform_rubrics(rubrics, workspace_id=DEFAULT_WORKSPACE_ID)

    # 3. Input History
    input_history = (
        load_input_history(history_file=str(input_history_path))
        if input_history_path.is_file()
        else []
    )
    if input_history:
        db.save_input_history(input_history, workspace_id=DEFAULT_WORKSPACE_ID)

    # 4. Optimization Runs (resilient per-record loading; preserves newest-first order)
    runs = (
        load_optimization_history(optimization_history_file=str(opt_history_path))
        if opt_history_path.is_file()
        else []
    )
    if runs:
        # Insert oldest -> newest so AUTOINCREMENT ids align with chronological order
        for rec in reversed(runs):
            db.add_run(rec, workspace_id=DEFAULT_WORKSPACE_ID)

    # 5. Voice Profiles Metadata
    profiles = _discover_compiled_profiles(
        profiles_dir=resolved_profiles_dir,
        default_dialect=default_ws.default_dialect,
        warnings=warnings,
    )
    for prof in profiles:
        db.upsert_voice_profile(prof)

    # 6. Mark migration complete (idempotent guard)
    db.set_meta("json_migrated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    backup_dir_str = str(backup_dir) if backup_dir else None
    if backup_dir_str is not None:
        db.set_meta("json_backup_dir", backup_dir_str)
    sig_done = _db_file_sig(str(db_path))
    if sig_done is not None:
        _MIGRATED_DB_CACHE[resolved_db_key] = (sig_done, backup_dir_str)

    return MigrationReport(
        migrated=True,
        already_migrated=False,
        db_path=str(db_path),
        backup_dir=str(backup_dir) if backup_dir else None,
        backed_up_files=backed_up_files,
        workspaces_count=len(db.list_workspaces()),
        rubrics_count=len(rubrics),
        runs_count=len(runs),
        input_history_count=len(input_history),
        voice_profiles_count=len(profiles),
        warnings=warnings,
    )


def ensure_migrated(
    db_path: str = DB_FILE,
    data_dir: Optional[Path] = None,
    profiles_dir: Optional[Path] = None,
) -> MigrationReport:
    """Safe idempotent entry point invoked automatically on app/storage startup."""
    return migrate_json_to_sqlite(
        db_path=db_path,
        data_dir=data_dir,
        profiles_dir=profiles_dir,
        force=False,
    )


if __name__ == "__main__":
    report = migrate_json_to_sqlite()
    print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
