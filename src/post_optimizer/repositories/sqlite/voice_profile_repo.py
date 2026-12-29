"""SQLite repository for compiled GEPA voice profile metadata."""

import json
import sqlite3
from typing import Any, Callable, ContextManager, List, Optional

from post_optimizer.constants import DEFAULT_WORKSPACE_ID
from post_optimizer.models import VoiceProfileRecord
from post_optimizer.repositories.sqlite.connection import now_str, safe_json_dict


class SqliteVoiceProfileRepository:
    def __init__(
        self,
        tx: Callable[[], ContextManager[sqlite3.Connection]],
        ensure_default_workspace: Optional[Callable[[sqlite3.Connection], None]] = None,
    ) -> None:
        self._tx = tx
        self._ensure_default_workspace = ensure_default_workspace

    def upsert_voice_profile(self, profile: VoiceProfileRecord) -> VoiceProfileRecord:
        now = profile.updated_at or now_str()
        with self._tx() as conn:
            if self._ensure_default_workspace is not None:
                self._ensure_default_workspace(conn)
            conn.execute(
                """
                INSERT INTO voice_profiles (
                    workspace_id, platform_id, dialect, strategy,
                    artifact_path, val_metrics_json, trained_on_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(workspace_id, platform_id, dialect, strategy) DO UPDATE SET
                    artifact_path = excluded.artifact_path,
                    val_metrics_json = excluded.val_metrics_json,
                    trained_on_count = excluded.trained_on_count,
                    updated_at = excluded.updated_at
                """,
                (
                    profile.workspace_id,
                    profile.platform_id,
                    profile.dialect,
                    profile.strategy,
                    profile.artifact_path,
                    json.dumps(profile.val_metrics, ensure_ascii=False),
                    int(profile.trained_on_count),
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT id FROM voice_profiles
                WHERE workspace_id = ? AND platform_id = ? AND dialect = ? AND strategy = ?
                """,
                (
                    profile.workspace_id,
                    profile.platform_id,
                    profile.dialect,
                    profile.strategy,
                ),
            ).fetchone()
            pid = int(row["id"]) if row else None
        return profile.model_copy(update={"id": pid, "updated_at": now})

    def list_voice_profiles(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        platform_id: Optional[str] = None,
    ) -> List[VoiceProfileRecord]:
        with self._tx() as conn:
            if platform_id:
                rows = conn.execute(
                    "SELECT * FROM voice_profiles WHERE workspace_id = ? AND platform_id = ? ORDER BY updated_at DESC",
                    (workspace_id, platform_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM voice_profiles WHERE workspace_id = ? ORDER BY updated_at DESC",
                    (workspace_id,),
                ).fetchall()
        return [
            VoiceProfileRecord(
                id=int(row["id"]),
                workspace_id=row["workspace_id"],
                platform_id=row["platform_id"],
                dialect=row["dialect"],
                strategy=row["strategy"],
                artifact_path=row["artifact_path"],
                val_metrics=safe_json_dict(
                    row["val_metrics_json"],
                    f"voice_profiles[{row['id']}].val_metrics_json",
                ),
                trained_on_count=int(row["trained_on_count"] or 0),
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def delete_voice_profile(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        platform_id: str = "",
        strategy: Optional[str] = None,
    ) -> int:
        sql = "DELETE FROM voice_profiles WHERE workspace_id = ?"
        params: List[Any] = [workspace_id]
        if platform_id:
            sql += " AND platform_id = ?"
            params.append(platform_id)
        if strategy:
            sql += " AND strategy = ?"
            params.append(strategy)
        with self._tx() as conn:
            cur = conn.execute(sql, params)
            return int(cur.rowcount or 0)
