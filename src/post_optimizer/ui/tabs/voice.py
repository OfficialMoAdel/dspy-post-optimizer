"""Train My Voice (GEPA) & Personal Dialect Packs tab controller."""

from typing import List

from post_optimizer.ui.runtime_config import StudioRuntimeConfig, UiRuntimeDeps
from post_optimizer.ui.tabs.packs import render_packs_section
from post_optimizer.ui.views.gepa_trainer import render_gepa_trainer_tab


def render_voice_tab(
    cfg: StudioRuntimeConfig,
    deps: UiRuntimeDeps,
    *,
    fact_vault_text: str,
    banned_phrases: List[str],
) -> None:
    """Render Personal Dialect Pack extractor followed by GEPA voice profile trainer."""
    render_packs_section(cfg, deps)
    render_gepa_trainer_tab(
        available_models=cfg.available_models,
        gen_model=cfg.gen_model,
        eval_model=cfg.eval_model,
        adapter_key=cfg.adapter_key,
        active_platforms=cfg.active_platforms,
        persona=cfg.active_persona,
        language=cfg.output_language,
        arabic_dialect=cfg.arabic_dialect,
        workspace_id=cfg.active_workspace.id,
        fact_vault_text=fact_vault_text,
        banned_phrases=banned_phrases,
    )
