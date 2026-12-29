"""SQLite repository for Fact Vault entries and Preferred Glossary rules."""

import json
import sqlite3
from typing import Callable, ContextManager, List

from post_optimizer.constants import DEFAULT_WORKSPACE_ID
from post_optimizer.models import FactVaultEntry, GlossaryEntry
from post_optimizer.repositories.errors import StorageError
from post_optimizer.repositories.sqlite.connection import now_str, safe_json_loads


def _safe_json_str_list(raw: str | None, label: str) -> List[str]:
    parsed = safe_json_loads(raw, [], label)
    if not isinstance(parsed, list):
        return []
    return [str(x) for x in parsed if x is not None]


class SqliteKnowledgeRepository:
    def __init__(self, tx: Callable[[], ContextManager[sqlite3.Connection]]) -> None:
        self._tx = tx

    def list_facts(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> List[FactVaultEntry]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM fact_vault WHERE workspace_id = ? ORDER BY id ASC",
                (workspace_id,),
            ).fetchall()
        return [
            FactVaultEntry(
                id=int(row["id"]),
                workspace_id=row["workspace_id"],
                category=row["category"],
                content=row["content"],
                banned_phrases=_safe_json_str_list(
                    row["banned_phrases_json"],
                    f"fact_vault[{row['id']}].banned_phrases_json",
                ),
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def upsert_fact(self, entry: FactVaultEntry) -> FactVaultEntry:
        now = now_str()
        banned_json = json.dumps(entry.banned_phrases, ensure_ascii=False)
        with self._tx() as conn:
            if entry.id is not None:
                cur = conn.execute(
                    """
                    UPDATE fact_vault
                    SET category = ?, content = ?, banned_phrases_json = ?, updated_at = ?
                    WHERE id = ? AND workspace_id = ?
                    """,
                    (
                        entry.category,
                        entry.content,
                        banned_json,
                        now,
                        entry.id,
                        entry.workspace_id,
                    ),
                )
                if cur.rowcount == 0:
                    raise StorageError(
                        f"Fact #{entry.id} not found in workspace '{entry.workspace_id}'."
                    )
                fact_id = entry.id
            else:
                cur = conn.execute(
                    """
                    INSERT INTO fact_vault
                        (workspace_id, category, content, banned_phrases_json, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (entry.workspace_id, entry.category, entry.content, banned_json, now),
                )
                fact_id = int(cur.lastrowid or 0)
        return entry.model_copy(update={"id": fact_id, "updated_at": now})

    def delete_fact(self, fact_id: int) -> bool:
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM fact_vault WHERE id = ?", (fact_id,))
            return cur.rowcount > 0

    def list_glossary(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> List[GlossaryEntry]:
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT * FROM glossary_entries
                WHERE workspace_id = ?
                ORDER BY priority DESC, LOWER(source) ASC, id ASC
                """,
                (workspace_id,),
            ).fetchall()
        return [
            GlossaryEntry(
                id=int(row["id"]),
                workspace_id=row["workspace_id"],
                source=row["source"],
                target=row["target"],
                variants=_safe_json_str_list(
                    row["variants_json"],
                    f"glossary_entries[{row['id']}].variants_json",
                ),
                kind=row["kind"],
                priority=int(row["priority"] or 70),
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def upsert_glossary_entry(self, entry: GlossaryEntry) -> GlossaryEntry:
        now = now_str()
        variants_json = json.dumps(list(entry.variants or []), ensure_ascii=False)
        with self._tx() as conn:
            if entry.id is not None:
                cur = conn.execute(
                    """
                    UPDATE glossary_entries
                    SET source = ?, target = ?, variants_json = ?, kind = ?, priority = ?, updated_at = ?
                    WHERE id = ? AND workspace_id = ?
                    """,
                    (
                        entry.source.strip(),
                        entry.target.strip(),
                        variants_json,
                        entry.kind,
                        int(entry.priority),
                        now,
                        entry.id,
                        entry.workspace_id,
                    ),
                )
                if cur.rowcount == 0:
                    raise StorageError(
                        f"Glossary entry #{entry.id} not found in workspace '{entry.workspace_id}'."
                    )
                entry_id = entry.id
            else:
                cur = conn.execute(
                    """
                    INSERT INTO glossary_entries
                        (workspace_id, source, target, variants_json, kind, priority, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.workspace_id,
                        entry.source.strip(),
                        entry.target.strip(),
                        variants_json,
                        entry.kind,
                        int(entry.priority),
                        now,
                    ),
                )
                entry_id = int(cur.lastrowid or 0)
        return entry.model_copy(
            update={
                "id": entry_id,
                "source": entry.source.strip(),
                "target": entry.target.strip(),
                "updated_at": now,
            }
        )

    def delete_glossary_entry(self, entry_id: int) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM glossary_entries WHERE id = ?", (entry_id,)
            )
            return cur.rowcount > 0
