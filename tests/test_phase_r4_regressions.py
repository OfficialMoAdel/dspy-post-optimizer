"""Regression tests for Phase R4 (P3): UI stale-state sync, lazy DB export, Vault/Diff/Inspector/State controllers."""

from pathlib import Path
from typing import Any, Dict

import pytest

from post_optimizer import utils
from post_optimizer.constants import DEFAULT_WORKSPACE_ID
from post_optimizer.models import OptimizationRecord
from post_optimizer.ui.html_renderers import render_word_diff_html
from post_optimizer.ui.state.composer_state import ComposerStateController
from post_optimizer.ui.state.run_state import RunStateController
from post_optimizer.ui.state.workspace_state import WorkspaceStateController
from post_optimizer.ui.views.inspector import _unique_chart_column_names

APP_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py"
)


def _setup_mock_studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> Path:
    def _mock_catalog(free_only: bool = False) -> Dict[str, str]:
        return {"Claude Sonnet 4.5": "openrouter/anthropic/claude-sonnet-4.5"}

    db_file = tmp_path / f"{name}.db"
    profiles_dir = tmp_path / f"{name}_profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(utils, "DB_FILE", str(db_file))
    monkeypatch.setattr(
        "post_optimizer.core.gepa_trainer.COMPILED_PROFILES_DIR", str(profiles_dir)
    )
    monkeypatch.setattr("post_optimizer.ui.app.fetch_openrouter_models", _mock_catalog)
    monkeypatch.setattr(
        "post_optimizer.ui.app.cached_openrouter_catalog",
        lambda free_only=False: (_mock_catalog(free_only), {}),
    )
    monkeypatch.setattr("post_optimizer.ui.app.initialize_dspy", lambda *a, **kw: True)
    return db_file


def test_r4_html_diff_newline_replace_and_wrapped_trailing_newline() -> None:
    # 1. Newline-only replace preserves paragraph break instead of collapsing (#161)
    diff_nl = render_word_diff_html("para1\n\npara2", "para1\npara2")
    assert "\n" in diff_nl
    assert "para1 para2" not in diff_nl

    # 2. Trailing newline inside a <span> does NOT inject a stray space on next line (#89)
    diff_wrap = render_word_diff_html("A B\nC", "A C")
    assert "</span> C" not in diff_wrap
    assert "</span>C" in diff_wrap


def test_r4_unique_chart_column_names_never_collide() -> None:
    # Even when a raw label already ends in " (2)", generated names stay strictly unique (#118)
    raw = ["Hook", "Hook (2)", "Hook", "Hook"]
    cols = _unique_chart_column_names(raw)
    assert len(cols) == len(set(cols))


def test_r4_state_controllers_enforce_invariants() -> None:
    state: Dict[str, Any] = {
        "platform_id": "x_single",
        "active_platforms": ["x_single", "linkedin_post"],
        "best_content": "stale content",
        "optimizing_text": "",
        "optimization_running": False,
    }
    composer = ComposerStateController(state)
    # Whitespace-only input must NOT wedge optimization_running=True (#162)
    composer.start_run_for_text("   \n  ")
    assert state["optimization_running"] is False
    assert state["best_content"] == "stale content"

    # Valid input resets prior outputs and starts run
    composer.start_run_for_text("New post idea")
    assert state["optimization_running"] is True
    assert state["optimizing_text"] == "New post idea"
    assert state["best_content"] == ""

    # RunStateController prepare_new_execution & reset_run
    run_ctrl = RunStateController(state)
    state["last_error"] = "old error"
    run_ctrl.prepare_new_execution()
    assert state["last_error"] == ""

    # WorkspaceStateController select_platform distinguishes [] vs None (#87)
    ws_ctrl = WorkspaceStateController(state)
    resolved = ws_ctrl.select_platform("linkedin_post", active_platforms=[])
    assert resolved == "linkedin_post"
    assert len(state["active_platforms"]) >= 2


def test_r4_apptest_lazy_export_stale_radio_inline_edit_vault_clear_and_history_clamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    _setup_mock_studio(tmp_path, monkeypatch, "r4_studio")

    # Track calls to export_database_json -> must NOT run eagerly on normal reruns (#175)
    export_calls = 0

    def _spy_export() -> str:
        nonlocal export_calls
        export_calls += 1
        return "{}"

    monkeypatch.setattr("post_optimizer.ui.tabs.composer.export_database_json", _spy_export)
    monkeypatch.setattr("post_optimizer.ui.sidebar.export_database_json", _spy_export)

    # Pre-seed 20 runs so pagination has 2 pages
    utils.ensure_database_migrated()
    db = utils.get_database()
    for i in range(20):
        db.add_run(
            OptimizationRecord(
                workspace_id=DEFAULT_WORKSPACE_ID,
                timestamp=f"2026-12-29 00:00:{i:02d}",
                mode="single",
                platform_id="x_single",
                input_text=f"topic-{i} {'unique-needle' if i == 0 else 'common'}",
                best_output=f"output-{i}",
                best_score=8.0,
                iterations_run=1,
                generator_model="openrouter/test/gen",
                evaluator_model="openrouter/test/eval",
                categories=["Clarity"],
            ),
            DEFAULT_WORKSPACE_ID,
        )

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    # Deferred download_button callable must not eagerly dump SQLite on render!
    assert export_calls == 0

    # 1. History pagination clamp when narrowing filter (#163)
    page_input = next(ni for ni in at.number_input if ni.key == "history_page_num")
    page_input.set_value(2).run()
    assert not at.exception
    search_box = next(ti for ti in at.text_input if ti.key == "history_search_query")
    search_box.set_value("unique-needle").run()
    assert not at.exception

    # 2. Stale angle_switcher_radio does NOT override a fresh run's winner (#167)
    at.session_state["current_run_id"] = 101
    at.session_state["optimizing_text"] = "Run 1"
    at.session_state["best_content"] = "Run 1 Angle 1"
    at.session_state["parallel_candidates"] = [
        {"angle": "Contrarian", "draft": "Run 1 Angle 1", "valid": "yes"},
        {"angle": "Story", "draft": "Run 1 Angle 2", "valid": "yes"},
    ]
    at.session_state["selected_angle_index"] = 0
    at.run()
    assert not at.exception
    radio = next(r for r in at.radio if r.key == "angle_switcher_radio")
    radio.set_value("2. Story").run()
    assert not at.exception
    assert at.session_state["best_content"] == "Run 1 Angle 2"

    # Simulate a brand-new run where winner is index 0 -> radio must reset to "1. Contrarian"
    at.session_state["current_run_id"] = 202
    at.session_state["best_content"] = "Run 2 Winner"
    at.session_state["parallel_candidates"] = [
        {"angle": "Contrarian", "draft": "Run 2 Winner", "valid": "yes"},
        {"angle": "Story", "draft": "Run 2 Runner-up", "valid": "yes"},
    ]
    at.session_state["selected_angle_index"] = 0
    at.run()
    assert not at.exception
    assert at.session_state["best_content"] == "Run 2 Winner"

    # 3. Inline editor keeps exact key `inline_edit_single_x_single` and refreshes on new run (#168)
    at.session_state["editing_anchor"] = True
    at.run()
    assert not at.exception
    ed = next(ta for ta in at.text_area if ta.key == "inline_edit_single_x_single")
    assert ed.value == "Run 2 Winner"
    at.session_state["current_run_id"] = 303
    at.session_state["best_content"] = "Run 3 Fresh Draft"
    at.run()
    assert not at.exception
    ed2 = next(ta for ta in at.text_area if ta.key == "inline_edit_single_x_single")
    assert ed2.value == "Run 3 Fresh Draft"

    # 4. Vault Fact & Glossary save clears inputs safely & prevents duplicate facts (#164, #169)
    fv_content = next(ta for ta in at.text_area if ta.key == "fv_content_default")
    fv_content.set_value("Cold brew 95 EGP every Friday.").run()
    fv_save = next(b for b in at.button if b.key == "fv_save_btn_default")
    fv_save.click().run()
    assert not at.exception
    assert len(utils.list_facts(DEFAULT_WORKSPACE_ID)) == 1
    fv_after = next(ta for ta in at.text_area if ta.key == "fv_content_default")
    assert fv_after.value == ""

    # Glossary save clears inputs and updates existing source instead of duplicating
    gl_src = next(ti for ti in at.text_input if ti.key == "gl_source_default")
    gl_tgt = next(ti for ti in at.text_input if ti.key == "gl_target_default")
    gl_src.set_value("R&D `core`").run()
    gl_tgt.set_value("R&D Core").run()
    gl_save = next(b for b in at.button if b.key == "gl_save_btn_default")
    gl_save.click().run()
    assert not at.exception
    assert len(utils.list_glossary(DEFAULT_WORKSPACE_ID)) == 1
    assert next(ti for ti in at.text_input if ti.key == "gl_source_default").value == ""

    # Re-adding same glossary source updates in place (count remains 1)
    next(ti for ti in at.text_input if ti.key == "gl_source_default").set_value("R&D `core`").run()
    next(ti for ti in at.text_input if ti.key == "gl_target_default").set_value("R&D Core v2").run()
    next(b for b in at.button if b.key == "gl_save_btn_default").click().run()
    assert not at.exception
    gl_entries = utils.list_glossary(DEFAULT_WORKSPACE_ID)
    assert len(gl_entries) == 1
    assert gl_entries[0].target == "R&D Core v2"
