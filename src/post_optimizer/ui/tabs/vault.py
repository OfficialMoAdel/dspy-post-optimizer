"""Brand & Fact Vault tab controller."""

from typing import List, Optional

from post_optimizer.models import FactVaultEntry, GlossaryEntry, RegisterPack
from post_optimizer.ui.runtime_config import StudioRuntimeConfig
from post_optimizer.ui.views.vault import render_fact_vault_tab


def render_vault_tab(
    cfg: StudioRuntimeConfig,
    *,
    workspace_facts: List[FactVaultEntry],
    workspace_glossary: List[GlossaryEntry],
    active_register_pack: Optional[RegisterPack],
) -> None:
    """Render the Brand & Fact Vault + Preferred Glossary tab."""
    render_fact_vault_tab(
        workspace=cfg.active_workspace,
        facts=workspace_facts,
        glossary_entries=workspace_glossary,
        register_pack=active_register_pack,
    )
