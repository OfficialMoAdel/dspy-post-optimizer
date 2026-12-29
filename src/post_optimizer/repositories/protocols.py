"""Persistence layer protocols and error contracts (zero I/O, zero Streamlit)."""

from typing import Any, Callable, Collection, Dict, List, Optional, Protocol, Sequence, Union

from post_optimizer.models import (
    CascadeDraft,
    CascadeOutputRecord,
    CategoryConfig,
    FactVaultEntry,
    GlossaryEntry,
    OptimizationRecord,
    VoiceProfileRecord,
    Workspace,
)


# Public sentinel distinguishing omitted optional update arguments from explicit `None`
class UnsetType:
    """Singleton sentinel type distinguishing omitted optional update args from explicit `None`."""

    __slots__ = ()
    _instance: Optional["UnsetType"] = None

    def __new__(cls) -> "UnsetType":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNSET"


UNSET: UnsetType = UnsetType()


class WorkspaceRepository(Protocol):
    def list_workspaces(self) -> List[Workspace]: ...
    def get_workspace(self, workspace_id: str) -> Optional[Workspace]: ...
    def upsert_workspace(self, workspace: Workspace) -> Workspace: ...
    def delete_workspace(self, workspace_id: str) -> bool: ...
    def clear_register_pack_links_conn(self, conn: Any, pack_id: str) -> int: ...


class KnowledgeRepository(Protocol):
    def list_facts(self, workspace_id: str) -> List[FactVaultEntry]: ...
    def upsert_fact(self, entry: FactVaultEntry) -> FactVaultEntry: ...
    def delete_fact(self, fact_id: int) -> bool: ...
    def list_glossary(self, workspace_id: str) -> List[GlossaryEntry]: ...
    def upsert_glossary_entry(self, entry: GlossaryEntry) -> GlossaryEntry: ...
    def delete_glossary_entry(self, entry_id: int) -> bool: ...


class RunRepository(Protocol):
    def add_run(self, record: OptimizationRecord, workspace_id: str) -> int: ...
    def update_run_feedback(
        self,
        run_id: int,
        human_final_output: Union[str, List[str], None, UnsetType] = UNSET,
        outcome_tag: Union[str, None, UnsetType] = UNSET,
        *,
        clear_outcome_tag: bool = False,
    ) -> bool: ...
    def list_runs(
        self, workspace_id: str, limit: Optional[int] = None
    ) -> List[OptimizationRecord]: ...
    def sync_runs(
        self, records: Sequence[OptimizationRecord], workspace_id: str
    ) -> List[OptimizationRecord]: ...
    def save_cascade_outputs(
        self, run_id: int, drafts: Sequence[CascadeDraft]
    ) -> List[CascadeOutputRecord]: ...
    def list_cascade_outputs(self, run_id: int) -> List[CascadeOutputRecord]: ...
    def load_input_history(self, workspace_id: str) -> List[str]: ...
    def save_input_history(
        self, history: Sequence[str], workspace_id: str
    ) -> None: ...


class SettingsRubricRepository(Protocol):
    def load_platform_rubrics(
        self, workspace_id: str
    ) -> Dict[str, List[CategoryConfig]]: ...
    def save_platform_rubrics(
        self,
        platform_categories: Dict[str, List[CategoryConfig]],
        workspace_id: str,
    ) -> None: ...
    def load_settings(
        self,
        *,
        valid_adapters_provider: Optional[Callable[[], Collection[str]]] = None,
    ) -> Dict[str, Any]: ...
    def save_settings(self, settings: Dict[str, Any]) -> None: ...
    def clear_register_pack_setting_conn(self, conn: Any, pack_id: str) -> int: ...


class VoiceProfileRepository(Protocol):
    def upsert_voice_profile(self, profile: VoiceProfileRecord) -> VoiceProfileRecord: ...
    def list_voice_profiles(
        self, workspace_id: str, platform_id: Optional[str] = None
    ) -> List[VoiceProfileRecord]: ...
    def delete_voice_profile(
        self,
        workspace_id: str,
        platform_id: str = "",
        strategy: Optional[str] = None,
    ) -> int: ...


class ExportRepository(Protocol):
    def export_all_to_dict(self) -> Dict[str, Any]: ...
    def export_all_to_json(self) -> str: ...
