"""SQLite repository for optimization runs, cascade outputs, and input history."""

import json
import logging
import math
import sqlite3
from typing import Any, Callable, ContextManager, List, Optional, Sequence, Union

from post_optimizer.constants import (
    DEFAULT_ADAPTER,
    DEFAULT_WORKSPACE_ID,
    MAX_HISTORY_ITEMS,
    MAX_OPTIMIZATION_HISTORY_ITEMS,
)
from post_optimizer.models import (
    CascadeDraft,
    CascadeOutputRecord,
    OptimizationRecord,
)
from post_optimizer.repositories.protocols import UnsetType
from post_optimizer.repositories.sqlite.connection import (
    _UNSET,
    now_str,
    safe_json_dict,
    safe_str_list,
)

logger = logging.getLogger(__name__)


def _safe_float(value: Any, default: float, label: str) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        logger.warning("Skipping boolean float value in %s: %r", label, value)
        return default
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        logger.warning("Skipping non-numeric float in %s: %s", label, exc)
        return default
    if not math.isfinite(result):
        logger.warning("Skipping non-finite float in %s: %s", label, result)
        return default
    return result


def _safe_int(value: Any, default: int, label: str) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        logger.warning("Skipping boolean integer value in %s: %r", label, value)
        return default
    if isinstance(value, float) and not math.isfinite(value):
        logger.warning("Skipping non-finite integer value in %s: %s", label, value)
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        logger.warning("Skipping non-integer value in %s: %s", label, exc)
        return default


def _safe_str_list(value: Any, label: str) -> List[str]:
    return safe_str_list(value, label)


def encode_output(value: Optional[Union[str, List[str]]]) -> Optional[str]:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)


def decode_output(raw: Optional[str]) -> Optional[Union[str, List[str]]]:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, (str, list)):
            return parsed
    except Exception:
        pass
    return raw


class SqliteRunRepository:
    def __init__(
        self,
        tx: Callable[[], ContextManager[sqlite3.Connection]],
        ensure_default_workspace: Callable[[sqlite3.Connection], None],
    ) -> None:
        self._tx = tx
        self._ensure_default_workspace = ensure_default_workspace

    @staticmethod
    def row_to_optimization_record(row: sqlite3.Row) -> OptimizationRecord:
        run_id = row["id"]
        tokens_meta = safe_json_dict(
            row["tokens_json"], f"runs[{run_id}].tokens_json"
        )
        models_meta = safe_json_dict(
            row["models_json"], f"runs[{run_id}].models_json"
        )
        ai_best = decode_output(row["ai_best_output"])
        human_final = decode_output(row["human_final_output"])
        pid = row["platform_id"] or "x_single"
        mode = models_meta.get(
            "mode", "thread" if pid in ("x_thread", "instagram_carousel") else "single"
        )
        return OptimizationRecord(
            id=int(row["id"]),
            workspace_id=row["workspace_id"],
            timestamp=row["created_at"],
            mode=str(mode),
            platform_id=pid,
            input_text=row["input_text"],
            best_output=ai_best if ai_best is not None else "",
            human_final_output=human_final,
            outcome_tag=row["outcome_tag"],
            best_score=_safe_float(
                models_meta.get("best_score"), 0.0, f"runs[{run_id}].best_score"
            ),
            iterations_run=_safe_int(
                models_meta.get("iterations_run"), 1, f"runs[{run_id}].iterations_run"
            ),
            generator_model=str(models_meta.get("generator_model") or ""),
            evaluator_model=str(models_meta.get("evaluator_model") or ""),
            categories=_safe_str_list(
                models_meta.get("categories"), f"runs[{run_id}].categories"
            ),
            total_tokens=_safe_int(
                tokens_meta.get("total_tokens"), 0, f"runs[{run_id}].total_tokens"
            ),
            cost_usd=_safe_float(
                row["cost_usd"], 0.0, f"runs[{run_id}].cost_usd"
            ),
            adapter_used=str(models_meta.get("adapter_used") or DEFAULT_ADAPTER),
            used_compiled_voice=bool(models_meta.get("used_compiled_voice", False)),
        )

    @staticmethod
    def _record_meta_json(record: OptimizationRecord) -> tuple[str, str]:
        """Serialize `(tokens_json, models_json)` for a run row consistently across insert/upsert paths."""
        tokens_json = json.dumps({"total_tokens": record.total_tokens}, ensure_ascii=False)
        models_json = json.dumps(
            {
                "mode": record.mode,
                "best_score": record.best_score,
                "iterations_run": record.iterations_run,
                "generator_model": record.generator_model,
                "evaluator_model": record.evaluator_model,
                "categories": record.categories,
                "adapter_used": record.adapter_used,
                "used_compiled_voice": record.used_compiled_voice,
            },
            ensure_ascii=False,
        )
        return tokens_json, models_json

    @classmethod
    def _insert_run_conn(
        cls,
        conn: sqlite3.Connection,
        record: OptimizationRecord,
        workspace_id: str,
    ) -> int:
        tokens_json, models_json = cls._record_meta_json(record)
        cur = conn.execute(
            """
            INSERT INTO runs (
                workspace_id, platform_id, input_text, ai_best_output,
                human_final_output, outcome_tag, tokens_json, cost_usd,
                models_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                workspace_id,
                record.platform_id,
                record.input_text,
                encode_output(record.best_output) or '""',
                encode_output(record.human_final_output),
                record.outcome_tag,
                tokens_json,
                float(record.cost_usd),
                models_json,
                record.timestamp or now_str(),
            ),
        )
        return int(cur.lastrowid or 0)

    def add_run(
        self,
        record: OptimizationRecord,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> int:
        with self._tx() as conn:
            self._ensure_default_workspace(conn)
            return self._insert_run_conn(conn, record, workspace_id)

    def update_run_feedback(
        self,
        run_id: int,
        human_final_output: Union[str, List[str], None, UnsetType] = _UNSET,
        outcome_tag: Union[str, None, UnsetType] = _UNSET,
        *,
        clear_outcome_tag: bool = False,
    ) -> bool:
        set_clauses: List[str] = []
        params: List[Any] = []

        if not isinstance(human_final_output, UnsetType):
            if human_final_output is not None:
                set_clauses.append("human_final_output = ?")
                params.append(encode_output(human_final_output))
        if clear_outcome_tag:
            set_clauses.append("outcome_tag = NULL")
        elif not isinstance(outcome_tag, UnsetType):
            set_clauses.append("outcome_tag = ?")
            params.append(outcome_tag)

        if not set_clauses:
            with self._tx() as conn:
                row = conn.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone()
                return row is not None

        params.append(run_id)
        with self._tx() as conn:
            cur = conn.execute(
                f"UPDATE runs SET {', '.join(set_clauses)} WHERE id = ?",
                params,
            )
            return cur.rowcount > 0

    def list_runs(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        limit: Optional[int] = None,
    ) -> List[OptimizationRecord]:
        sql = "SELECT * FROM runs WHERE workspace_id = ? ORDER BY id DESC"
        params: List[Any] = [workspace_id]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        with self._tx() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self.row_to_optimization_record(r) for r in rows]

    def sync_runs(
        self,
        records: Sequence[OptimizationRecord],
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> List[OptimizationRecord]:
        """Upsert a list of OptimizationRecord items (used by legacy save_optimization_history)."""
        capped = list(records)[:MAX_OPTIMIZATION_HISTORY_ITEMS]
        updated: List[OptimizationRecord] = []
        with self._tx() as conn:
            self._ensure_default_workspace(conn)
            for rec in reversed(capped):
                if rec.id is not None:
                    tokens_json, models_json = self._record_meta_json(rec)
                    cur = conn.execute(
                        """
                        UPDATE runs SET
                            platform_id = ?, input_text = ?, ai_best_output = ?,
                            human_final_output = COALESCE(?, human_final_output),
                            outcome_tag = COALESCE(?, outcome_tag),
                            tokens_json = ?, cost_usd = ?, models_json = ?, created_at = ?
                        WHERE id = ? AND workspace_id = ?
                        """,
                        (
                            rec.platform_id,
                            rec.input_text,
                            encode_output(rec.best_output) or '""',
                            encode_output(rec.human_final_output),
                            rec.outcome_tag,
                            tokens_json,
                            float(rec.cost_usd),
                            models_json,
                            rec.timestamp or now_str(),
                            rec.id,
                            workspace_id,
                        ),
                    )
                    if cur.rowcount == 0:
                        new_id = self._insert_run_conn(conn, rec, workspace_id)
                        updated.append(
                            rec.model_copy(
                                update={"id": new_id, "workspace_id": workspace_id}
                            )
                        )
                    else:
                        updated.append(rec.model_copy(update={"workspace_id": workspace_id}))
                else:
                    existing = conn.execute(
                        """
                        SELECT id FROM runs
                        WHERE workspace_id = ? AND created_at = ? AND platform_id = ? AND input_text = ?
                        LIMIT 1
                        """,
                        (workspace_id, rec.timestamp, rec.platform_id, rec.input_text),
                    ).fetchone()
                    if existing:
                        existing_id = int(existing["id"])
                        tokens_json, models_json = self._record_meta_json(rec)
                        conn.execute(
                            """
                            UPDATE runs SET
                                ai_best_output = ?,
                                human_final_output = COALESCE(?, human_final_output),
                                outcome_tag = COALESCE(?, outcome_tag),
                                tokens_json = ?,
                                cost_usd = ?,
                                models_json = ?
                            WHERE id = ?
                            """,
                            (
                                encode_output(rec.best_output) or '""',
                                encode_output(rec.human_final_output),
                                rec.outcome_tag,
                                tokens_json,
                                float(rec.cost_usd),
                                models_json,
                                existing_id,
                            ),
                        )
                        updated.append(
                            rec.model_copy(
                                update={"id": existing_id, "workspace_id": workspace_id}
                            )
                        )
                    else:
                        new_id = self._insert_run_conn(conn, rec, workspace_id)
                        updated.append(
                            rec.model_copy(
                                update={"id": new_id, "workspace_id": workspace_id}
                            )
                        )
        updated.reverse()
        return updated

    def save_cascade_outputs(
        self, run_id: int, drafts: Sequence[CascadeDraft]
    ) -> List[CascadeOutputRecord]:
        saved: List[CascadeOutputRecord] = []
        with self._tx() as conn:
            conn.execute("DELETE FROM cascade_outputs WHERE run_id = ?", (run_id,))
            for d in drafts:
                cur = conn.execute(
                    """
                    INSERT INTO cascade_outputs
                        (run_id, target_platform_id, content_json, visual_idea, error_text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        d.platform_id,
                        json.dumps(d.content, ensure_ascii=False),
                        d.visual_suggestion or "",
                        d.error,
                    ),
                )
                saved.append(
                    CascadeOutputRecord(
                        id=int(cur.lastrowid or 0),
                        run_id=run_id,
                        target_platform_id=d.platform_id,
                        content=d.content,
                        visual_idea=d.visual_suggestion or "",
                        error_text=d.error,
                    )
                )
        return saved

    def list_cascade_outputs(self, run_id: int) -> List[CascadeOutputRecord]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM cascade_outputs WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
        return [
            CascadeOutputRecord(
                id=int(row["id"]),
                run_id=int(row["run_id"]),
                target_platform_id=row["target_platform_id"],
                content=decode_output(row["content_json"]) or "",
                visual_idea=row["visual_idea"] or "",
                error_text=row["error_text"],
            )
            for row in rows
        ]

    def load_input_history(
        self, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> List[str]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT content FROM input_history WHERE workspace_id = ? ORDER BY id ASC",
                (workspace_id,),
            ).fetchall()
        return [str(row["content"]) for row in rows]

    def save_input_history(
        self,
        history: Sequence[str],
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> None:
        now = now_str()
        items = [str(item) for item in list(history)[:MAX_HISTORY_ITEMS] if str(item).strip()]
        with self._tx() as conn:
            self._ensure_default_workspace(conn)
            conn.execute(
                "DELETE FROM input_history WHERE workspace_id = ?", (workspace_id,)
            )
            conn.executemany(
                "INSERT INTO input_history (workspace_id, content, created_at) VALUES (?, ?, ?)",
                [(workspace_id, content, now) for content in items],
            )
