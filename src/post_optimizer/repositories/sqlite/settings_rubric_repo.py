"""SQLite repository for app_settings, platform_rubrics, and register-pack setting cleanup."""

import json
import logging
import sqlite3
from typing import Any, Callable, Collection, ContextManager, Dict, List, Optional

from post_optimizer.constants import DEFAULT_WORKSPACE_ID
from post_optimizer.models import CategoryConfig
from post_optimizer.platforms import PLATFORM_PROFILES
from post_optimizer.repositories.sqlite.connection import now_str
from post_optimizer.shared.rubrics import normalize_categories
from post_optimizer.shared.settings import normalize_settings

logger = logging.getLogger(__name__)


class SqliteSettingsRubricRepository:
    def __init__(
        self,
        tx: Callable[[], ContextManager[sqlite3.Connection]],
        ensure_default_workspace: Callable[[sqlite3.Connection], None],
        valid_adapters_provider: Optional[Callable[[], Collection[str]]] = None,
    ) -> None:
        self._tx = tx
        self._ensure_default_workspace = ensure_default_workspace
        self._valid_adapters_provider = valid_adapters_provider

    def load_platform_rubrics(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> Dict[str, List[CategoryConfig]]:
        result: Dict[str, List[CategoryConfig]] = {
            pid: [CategoryConfig(**c.model_dump()) for c in prof.default_categories]
            for pid, prof in PLATFORM_PROFILES.items()
        }
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT platform_id, categories_json FROM platform_rubrics WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()
        for row in rows:
            pid = row["platform_id"]
            if pid in result:
                try:
                    raw = json.loads(row["categories_json"])
                    if isinstance(raw, list) and raw:
                        result[pid] = normalize_categories(raw)
                except Exception as exc:
                    logger.warning("Failed to parse rubric for %s: %s", pid, exc)
        return result

    def save_platform_rubrics(
        self,
        platform_categories: Dict[str, List[CategoryConfig]],
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> None:
        with self._tx() as conn:
            self._ensure_default_workspace(conn)
            for pid, cats in platform_categories.items():
                payload = [c.model_dump() for c in normalize_categories(cats)]
                conn.execute(
                    """
                    INSERT INTO platform_rubrics (workspace_id, platform_id, categories_json)
                    VALUES (?, ?, ?)
                    ON CONFLICT(workspace_id, platform_id) DO UPDATE SET
                        categories_json = excluded.categories_json
                    """,
                    (workspace_id, pid, json.dumps(payload, ensure_ascii=False)),
                )

    def load_settings(
        self,
        *,
        valid_adapters_provider: Optional[Callable[[], Collection[str]]] = None,
    ) -> Dict[str, Any]:
        with self._tx() as conn:
            rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
        provider = valid_adapters_provider or self._valid_adapters_provider
        valid_adapters = set(provider()) if provider is not None else None
        if not rows:
            defaults = normalize_settings(
                {},
                ensure_workspace_id=True,
                valid_adapters=valid_adapters,
            )
            self.save_settings(defaults)
            return defaults
        raw: Dict[str, Any] = {}
        for row in rows:
            try:
                raw[row["key"]] = json.loads(row["value_json"])
            except Exception:
                continue
        return normalize_settings(
            raw,
            ensure_workspace_id=True,
            valid_adapters=valid_adapters,
        )

    def save_settings(self, settings: Dict[str, Any]) -> None:
        now = now_str()
        with self._tx() as conn:
            for key, val in settings.items():
                conn.execute(
                    """
                    INSERT INTO app_settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (str(key), json.dumps(val, ensure_ascii=False), now),
                )

    @staticmethod
    def clear_register_pack_setting_conn(conn: Any, pack_id: str) -> int:
        clean_id = (pack_id or "").strip().lower()
        if not clean_id:
            return 0
        row = conn.execute(
            "SELECT value_json FROM app_settings WHERE key = 'register_pack_id'"
        ).fetchone()
        if row is None:
            return 0
        try:
            current = json.loads(row["value_json"])
        except Exception:
            return 0
        if isinstance(current, str) and current.strip().lower() == clean_id:
            conn.execute(
                """
                UPDATE app_settings
                SET value_json = '""', updated_at = ?
                WHERE key = 'register_pack_id'
                """,
                (now_str(),),
            )
            return 1
        return 0
