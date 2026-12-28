"""Focused Streamlit presentation views split by UI capability."""

from post_optimizer.ui.views.campaign import render_campaign_generator_tab
from post_optimizer.ui.views.cascade import render_cascade_section
from post_optimizer.ui.views.gepa_trainer import render_gepa_trainer_tab
from post_optimizer.ui.views.history import (
    render_run_outcome_bar,
    render_saved_results_history,
    render_voice_nudge_banner,
)
from post_optimizer.ui.views.ingest import render_ingest_panel
from post_optimizer.ui.views.inspector import (
    _unique_chart_column_names,  # noqa: F401
    render_diff_and_score_tab,
    render_inspector_panels,
    render_judge_critique_tab,
    render_telemetry_strip,
    unique_chart_column_names,
)
from post_optimizer.ui.views.pack_extractor import render_personal_pack_extractor_panel
from post_optimizer.ui.views.preview import (
    _char_badge,  # noqa: F401
    _pack_highlight_kwargs,  # noqa: F401
    char_badge,
    render_preview_workspace,
    split_at_fold_line,
)
from post_optimizer.ui.views.styles import (
    render_category_management,
    render_custom_css,
    render_main_header,
    render_route_recommendation,
)
from post_optimizer.ui.views.vault import render_fact_vault_tab

__all__ = [
    "char_badge",
    "render_campaign_generator_tab",
    "render_cascade_section",
    "render_category_management",
    "render_custom_css",
    "render_diff_and_score_tab",
    "render_fact_vault_tab",
    "render_gepa_trainer_tab",
    "render_ingest_panel",
    "render_inspector_panels",
    "render_judge_critique_tab",
    "render_main_header",
    "render_personal_pack_extractor_panel",
    "render_preview_workspace",
    "render_route_recommendation",
    "render_run_outcome_bar",
    "render_saved_results_history",
    "render_telemetry_strip",
    "render_voice_nudge_banner",
    "split_at_fold_line",
    "unique_chart_column_names",
]
