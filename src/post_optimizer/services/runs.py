"""Optimization run history, feedback updates, cascade outputs, input history, and JSON export service."""

from typing import List, Optional, Sequence, Union

from post_optimizer.config.container import AppContainer
from post_optimizer.constants import (
    DEFAULT_WORKSPACE_ID,
    MAX_HISTORY_ITEMS,
    MAX_OPTIMIZATION_HISTORY_ITEMS,
)
from post_optimizer.models import (
    CascadeDraft,
    CascadeOutputRecord,
    OptimizationRecord,
)
from post_optimizer.repositories.protocols import UNSET, _UnsetType
from post_optimizer.services.workspaces import resolve_container


def list_runs(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    limit: Optional[int] = None,
    *,
    container: Optional[AppContainer] = None,
) -> List[OptimizationRecord]:
    return resolve_container(container).runs.list_runs(workspace_id, limit=limit)


def sync_runs(
    records: Sequence[OptimizationRecord],
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> List[OptimizationRecord]:
    return resolve_container(container).runs.sync_runs(records, workspace_id)


def update_run_feedback(
    run_id: int,
    human_final_output: Union[str, List[str], None, _UnsetType] = UNSET,
    outcome_tag: Union[str, None, _UnsetType] = UNSET,
    *,
    clear_outcome_tag: bool = False,
    container: Optional[AppContainer] = None,
) -> bool:
    return resolve_container(container).runs.update_run_feedback(
        run_id,
        human_final_output=human_final_output,
        outcome_tag=outcome_tag,
        clear_outcome_tag=clear_outcome_tag,
    )


def save_cascade_outputs(
    run_id: int,
    drafts: Sequence[CascadeDraft],
    *,
    container: Optional[AppContainer] = None,
) -> List[CascadeOutputRecord]:
    return resolve_container(container).runs.save_cascade_outputs(run_id, drafts)


def load_input_history(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> List[str]:
    return resolve_container(container).runs.load_input_history(workspace_id)


def save_input_history(
    history: Sequence[str],
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    container: Optional[AppContainer] = None,
) -> None:
    resolve_container(container).runs.save_input_history(history, workspace_id)


def prepend_input_history(history: Sequence[str], new_input: str) -> List[str]:
    """Deduplicate and prepend a non-empty input item capped to `MAX_HISTORY_ITEMS`."""
    cleaned = new_input.strip()
    if not cleaned:
        return list(history)
    updated = [item for item in history if item != cleaned]
    updated.insert(0, cleaned)
    return updated[:MAX_HISTORY_ITEMS]


def prepend_optimization_record(
    records: Sequence[OptimizationRecord],
    new_record: OptimizationRecord,
) -> List[OptimizationRecord]:
    """Prepend a new optimization record capped to `MAX_OPTIMIZATION_HISTORY_ITEMS`."""
    return ([new_record] + list(records))[:MAX_OPTIMIZATION_HISTORY_ITEMS]


def export_all_json(*, container: Optional[AppContainer] = None) -> str:
    return resolve_container(container).exporter.export_all_to_json()
