"""SQLite repository for consistent full-database portable JSON snapshots."""

import json
import logging
import math
import sqlite3
from typing import Any, Callable, ContextManager, Dict

from post_optimizer.repositories.sqlite.connection import (
    SCHEMA_VERSION,
    now_str,
    safe_json_loads,
)
from post_optimizer.repositories.sqlite.run_repo import SqliteRunRepository, decode_output

logger = logging.getLogger(__name__)
_safe_json_loads = safe_json_loads


def _sanitize_json_value(value: Any) -> Any:
    """Replace non-finite floats recursively so exported JSON is always strict RFC 8259."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    return value


class SqliteExportRepository:
    def __init__(self, tx: Callable[[], ContextManager[sqlite3.Connection]]) -> None:
        self._tx = tx

    def export_all_to_dict(self) -> Dict[str, Any]:
        """Export the entire SQLite database as a clean portable JSON-serializable dict."""
        with self._tx() as conn:
            workspaces = [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "active_platforms": _safe_json_loads(
                        r["active_platforms_json"], [], f"workspaces[{r['id']}].active_platforms_json"
                    ),
                    "default_persona": r["default_persona"],
                    "default_dialect": r["default_dialect"],
                    "default_register_pack": str(r["default_register_pack"] or ""),
                    "created_at": r["created_at"],
                }
                for r in conn.execute(
                    "SELECT * FROM workspaces ORDER BY created_at ASC"
                ).fetchall()
            ]
            fact_vault = [
                {
                    "id": int(r["id"]),
                    "workspace_id": r["workspace_id"],
                    "category": r["category"],
                    "content": r["content"],
                    "banned_phrases": _safe_json_loads(
                        r["banned_phrases_json"], [], f"fact_vault[{r['id']}].banned_phrases_json"
                    ),
                    "updated_at": r["updated_at"],
                }
                for r in conn.execute(
                    "SELECT * FROM fact_vault ORDER BY id ASC"
                ).fetchall()
            ]
            glossary_entries = [
                {
                    "id": int(r["id"]),
                    "workspace_id": r["workspace_id"],
                    "source": r["source"],
                    "target": r["target"],
                    "variants": _safe_json_loads(
                        r["variants_json"], [], f"glossary_entries[{r['id']}].variants_json"
                    ),
                    "kind": r["kind"],
                    "priority": int(r["priority"] or 70),
                    "updated_at": r["updated_at"],
                }
                for r in conn.execute(
                    "SELECT * FROM glossary_entries ORDER BY priority DESC, id ASC"
                ).fetchall()
            ]
            platform_rubrics = [
                {
                    "workspace_id": r["workspace_id"],
                    "platform_id": r["platform_id"],
                    "categories": _safe_json_loads(
                        r["categories_json"],
                        [],
                        f"platform_rubrics[{r['workspace_id']}:{r['platform_id']}].categories_json",
                    ),
                }
                for r in conn.execute(
                    "SELECT * FROM platform_rubrics ORDER BY workspace_id, platform_id"
                ).fetchall()
            ]
            runs = [
                SqliteRunRepository.row_to_optimization_record(r).model_dump()
                for r in conn.execute("SELECT * FROM runs ORDER BY id DESC").fetchall()
            ]
            cascade_outputs = [
                {
                    "id": int(r["id"]),
                    "run_id": int(r["run_id"]),
                    "target_platform_id": r["target_platform_id"],
                    "content": decode_output(r["content_json"]),
                    "visual_idea": r["visual_idea"],
                    "error_text": r["error_text"],
                }
                for r in conn.execute(
                    "SELECT * FROM cascade_outputs ORDER BY id ASC"
                ).fetchall()
            ]
            voice_profiles = [
                {
                    "id": int(r["id"]),
                    "workspace_id": r["workspace_id"],
                    "platform_id": r["platform_id"],
                    "dialect": r["dialect"],
                    "strategy": r["strategy"],
                    "artifact_path": r["artifact_path"],
                    "val_metrics": _safe_json_loads(
                        r["val_metrics_json"], {}, f"voice_profiles[{r['id']}].val_metrics_json"
                    ),
                    "trained_on_count": int(r["trained_on_count"] or 0),
                    "updated_at": r["updated_at"],
                }
                for r in conn.execute(
                    "SELECT * FROM voice_profiles ORDER BY id ASC"
                ).fetchall()
            ]
            settings_rows = conn.execute(
                "SELECT key, value_json FROM app_settings"
            ).fetchall()
            settings: Dict[str, Any] = {}
            for r in settings_rows:
                try:
                    settings[r["key"]] = json.loads(r["value_json"])
                except (ValueError, TypeError) as exc:
                    logger.warning(
                        "Skipping malformed JSON in app_settings[%s] during export: %s",
                        r["key"],
                        exc,
                    )
            input_history = [
                {
                    "workspace_id": r["workspace_id"],
                    "content": r["content"],
                    "created_at": r["created_at"],
                }
                for r in conn.execute(
                    "SELECT * FROM input_history ORDER BY id ASC"
                ).fetchall()
            ]

        return {
            "exported_at": now_str(),
            "schema_version": SCHEMA_VERSION,
            "workspaces": workspaces,
            "fact_vault": fact_vault,
            "glossary_entries": glossary_entries,
            "platform_rubrics": platform_rubrics,
            "runs": runs,
            "cascade_outputs": cascade_outputs,
            "voice_profiles": voice_profiles,
            "settings": settings,
            "input_history": input_history,
        }

    def export_all_to_json(self) -> str:
        return json.dumps(
            _sanitize_json_value(self.export_all_to_dict()),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
