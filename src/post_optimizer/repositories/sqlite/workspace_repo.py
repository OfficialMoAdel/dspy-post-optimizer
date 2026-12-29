"""SQLite repository for workspaces and register-pack link cleanup."""

import json
import sqlite3
from typing import Any, Callable, ContextManager, List, Optional

from post_optimizer.constants import DEFAULT_ACTIVE_PLATFORMS, DEFAULT_WORKSPACE_ID
from post_optimizer.models import Workspace
from post_optimizer.repositories.errors import StorageError
from post_optimizer.repositories.sqlite.connection import (
    now_str,
    safe_json_str_list,
)


class SqliteWorkspaceRepository:
    def __init__(self, tx: Callable[[], ContextManager[sqlite3.Connection]]) -> None:
        self._tx = tx

    def list_workspaces(self) -> List[Workspace]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM workspaces ORDER BY CASE WHEN id = ? THEN 0 ELSE 1 END, created_at ASC",
                (DEFAULT_WORKSPACE_ID,),
            ).fetchall()
        return [
            Workspace(
                id=row["id"],
                name=row["name"],
                active_platforms=safe_json_str_list(
                    row["active_platforms_json"],
                    f"workspaces[{row['id']}].active_platforms_json",
                ),
                default_persona=row["default_persona"],
                default_dialect=row["default_dialect"],
                default_register_pack=str(row["default_register_pack"] or ""),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def get_workspace(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> Optional[Workspace]:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE id = ?", (workspace_id,)
            ).fetchone()
        if row is None:
            return None
        return Workspace(
            id=row["id"],
            name=row["name"],
            active_platforms=safe_json_str_list(
                row["active_platforms_json"],
                f"workspaces[{row['id']}].active_platforms_json",
            ),
            default_persona=row["default_persona"],
            default_dialect=row["default_dialect"],
            default_register_pack=str(row["default_register_pack"] or ""),
            created_at=row["created_at"],
        )

    def upsert_workspace(self, workspace: Workspace) -> Workspace:
        created_at = workspace.created_at or now_str()
        platforms = list(workspace.active_platforms) or list(DEFAULT_ACTIVE_PLATFORMS)
        pack_id = str(workspace.default_register_pack or "").strip()
        platforms_json = json.dumps(platforms, ensure_ascii=False)
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO workspaces (
                    id, name, active_platforms_json, default_persona,
                    default_dialect, default_register_pack, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    active_platforms_json = excluded.active_platforms_json,
                    default_persona = excluded.default_persona,
                    default_dialect = excluded.default_dialect,
                    default_register_pack = excluded.default_register_pack
                """,
                (
                    workspace.id,
                    workspace.name,
                    platforms_json,
                    workspace.default_persona,
                    workspace.default_dialect,
                    pack_id,
                    created_at,
                ),
            )
        return workspace.model_copy(
            update={
                "active_platforms": platforms,
                "default_register_pack": pack_id,
                "created_at": created_at,
            }
        )

    def delete_workspace(self, workspace_id: str) -> bool:
        if workspace_id == DEFAULT_WORKSPACE_ID:
            raise StorageError("Cannot delete the default workspace.")
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))
            return cur.rowcount > 0

    @staticmethod
    def clear_register_pack_links_conn(conn: Any, pack_id: str) -> int:
        clean_id = (pack_id or "").strip().lower()
        if not clean_id:
            return 0
        cur = conn.execute(
            """
            UPDATE workspaces
            SET default_register_pack = ''
            WHERE LOWER(TRIM(default_register_pack)) = ?
            """,
            (clean_id,),
        )
        return int(cur.rowcount or 0)
