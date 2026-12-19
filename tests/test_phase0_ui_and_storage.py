"""Offline Phase 0 regression tests for atomic JSON storage, SessionStateManager, OptimizationManager, and Streamlit AppTest."""

import json
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from streamlit.testing.v1 import AppTest

from post_optimizer import utils
from post_optimizer.models import (
    CascadeDraft,
    CategoryConfig,
    CategoryEvaluation,
    EvaluationResult,
    OptimizationRecord,
    OptimizationStepResult,
    RouteRecommendation,
    TokenUsage,
)
from post_optimizer.platforms import get_platform_profile
from post_optimizer.ui.optimization_manager import OptimizationManager
from post_optimizer.ui.session_state_manager import SessionStateManager

APP_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py"
)


class AttrDict(dict):
    """Minimal Streamlit-like session_state dict supporting attribute access."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


# =============================================================================
# 1. Storage, Atomic Writes, Paid-Model Protection, & Adapter Availability
# =============================================================================


def test_atomic_write_and_resilient_history_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history_file = tmp_path / "optimization_history.json"
    monkeypatch.setattr(utils, "OPTIMIZATION_HISTORY_FILE", str(history_file))

    valid_records = [
        OptimizationRecord(
            timestamp=f"2026-12-18 10:00:0{i}",
            mode="single",
            platform_id="x_single",
            input_text=f"Idea {i}",
            best_output=f"Post {i}",
            best_score=8.5,
            iterations_run=2,
            generator_model="openrouter/test/model:free",
            evaluator_model="openrouter/test/model:free",
            categories=["Clarity"],
        ).model_dump()
        for i in range(9)
    ]
    # Insert 1 malformed record in the middle (missing required fields)
    corrupted = {"timestamp": "bad", "best_score": "not-a-float"}
    payload = valid_records[:4] + [corrupted] + valid_records[4:]
    utils._atomic_write_json(str(history_file), payload)

    loaded = utils.load_optimization_history()
    assert len(loaded) == 9
    assert [r.input_text for r in loaded] == [f"Idea {i}" for i in range(9)]
    # No leftover .tmp files
    assert list(tmp_path.glob("*.tmp")) == []


def test_load_settings_preserves_paid_model_and_rejects_phantom_baml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(utils, "SETTINGS_FILE", str(settings_file))

    settings_file.write_text(
        json.dumps(
            {
                "selected_model": "openrouter/anthropic/claude-sonnet-4.5",
                "evaluator_model": "openrouter/anthropic/claude-sonnet-4.5",
                "adapter": "baml",
                "platform_id": "linkedin_post",
            }
        ),
        encoding="utf-8",
    )

    loaded = utils.load_settings()
    assert loaded["selected_model"] == "openrouter/anthropic/claude-sonnet-4.5"
    # Paid model must automatically flip free_models_only to False so refresh never clobbers it
    assert loaded["free_models_only"] is False
    # Unsupported phantom 'baml' must normalize to a supported adapter
    assert loaded["adapter"] in utils.get_available_adapters().values()
    assert "baml" not in utils.get_available_adapters().values()
    assert loaded["platform_id"] == "linkedin_post"


# =============================================================================
# 2. SessionStateManager Isolation & Reset
# =============================================================================


def test_session_state_manager_isolates_mutable_defaults_across_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_a = AttrDict()
    session_b = AttrDict()
    settings = utils.get_default_settings()

    monkeypatch.setattr(
        "post_optimizer.ui.session_state_manager.st.session_state", session_a
    )
    SessionStateManager.initialize(
        platform_categories={},
        input_history=[],
        optimization_history=[],
        settings=settings,
    )

    monkeypatch.setattr(
        "post_optimizer.ui.session_state_manager.st.session_state", session_b
    )
    SessionStateManager.initialize(
        platform_categories={},
        input_history=[],
        optimization_history=[],
        settings=settings,
    )

    session_a.scores_history.append("sentinel")
    session_a.generator_inputs["k"] = "v"
    session_a.cascade_drafts.append("draft")

    assert session_b.scores_history == []
    assert session_b.generator_inputs == {}
    assert session_b.cascade_drafts == []

    # reset_optimization_state must also clear stale route_recommendation and last_error
    session_b.route_recommendation = RouteRecommendation(
        recommended_anchor="linkedin_post",
        recommended_cascade=["x_single"],
        suggested_parts=5,
        reasoning="old",
    )
    session_b.last_error = "old error"
    SessionStateManager.reset_optimization_state()
    assert session_b.route_recommendation is None
    assert session_b.last_error == ""


# =============================================================================
# 3. OptimizationManager Error Honesty & Incremental Persistence
# =============================================================================


def test_optimization_manager_surfaces_all_error_run_without_fake_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history_file = tmp_path / "optimization_history.json"
    monkeypatch.setattr(utils, "OPTIMIZATION_HISTORY_FILE", str(history_file))

    fake_state = AttrDict(
        platform_categories={"x_single": [CategoryConfig(name="Clarity", weight=1.0)]},
        optimization_history=[],
        selected_model="openrouter/test/m:free",
        evaluator_model="openrouter/test/m:free",
        adapter="xml",
        best_content="",
        best_score=0.0,
        iteration_count=0,
        scores_history=[],
        run_token_usage=TokenUsage(),
        last_error="",
        completion_message="",
    )
    monkeypatch.setattr(
        "post_optimizer.ui.optimization_manager.st.session_state", fake_state
    )
    monkeypatch.setattr(
        "post_optimizer.ui.session_state_manager.st.session_state", fake_state
    )

    baseline_eval = EvaluationResult(
        evaluations=[CategoryEvaluation(category="Clarity", reasoning="ok", score=8)],
        weights=[1.0],
    )

    class FailingOptimizer:
        on_status = None
        on_stream_chunk = None

        def optimize(self, text: str):
            yield OptimizationStepResult(
                iteration=0,
                best_content=text,
                candidate_content=text,
                evaluation=baseline_eval,
                is_improvement=True,
                is_baseline=True,
                patience_counter=0,
            )
            yield OptimizationStepResult(
                iteration=1,
                best_content=text,
                candidate_content="",
                evaluation=baseline_eval,
                is_improvement=False,
                patience_counter=1,
                error="429 Too Many Requests",
            )

    mgr = OptimizationManager(FailingOptimizer())  # type: ignore[arg-type]
    mgr.run_optimization(
        input_text="Raw draft",
        platform=get_platform_profile("x_single"),
        iterations=2,
        patience=1,
        progress_placeholder=MagicMock(),
        status_placeholder=MagicMock(),
        live_preview_placeholder=None,
    )

    # Error step must NOT append a duplicate score to scores_history
    assert len(fake_state.scores_history) == 1
    # Must NOT emit a fake green completion_message when all optimization iterations failed
    assert fake_state.completion_message == ""
    assert "429 Too Many Requests" in fake_state.last_error


# =============================================================================
# 4. Streamlit AppTest End-to-End UI Regression Tests (Fully Offline)
# =============================================================================


def _mock_catalog(free_only: bool = False) -> Dict[str, str]:
    models = {
        "🆓 Stub Free Model [stub/free:free]": "openrouter/stub/free:free",
    }
    if not free_only:
        models["Claude Sonnet 4.5 [anthropic/claude-sonnet-4.5]"] = (
            "openrouter/anthropic/claude-sonnet-4.5"
        )
    return models


def _patch_app_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_settings: Dict[str, Any] | None = None,
    initial_categories: Dict[str, List[dict]] | None = None,
) -> Path:
    settings_file = tmp_path / "settings.json"
    cats_file = tmp_path / "platform_categories.json"
    input_hist = tmp_path / "input_history.json"
    opt_hist = tmp_path / "optimization_history.json"
    profiles_dir = tmp_path / "compiled_profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)

    if initial_settings is not None:
        settings_file.write_text(json.dumps(initial_settings), encoding="utf-8")
    if initial_categories is not None:
        cats_file.write_text(json.dumps(initial_categories), encoding="utf-8")

    monkeypatch.setattr(utils, "SETTINGS_FILE", str(settings_file))
    monkeypatch.setattr(utils, "PLATFORM_CATEGORIES_FILE", str(cats_file))
    monkeypatch.setattr(utils, "CATEGORIES_FILE", str(tmp_path / "legacy_cats.json"))
    monkeypatch.setattr(
        utils, "THREAD_CATEGORIES_FILE", str(tmp_path / "legacy_thread_cats.json")
    )
    monkeypatch.setattr(utils, "HISTORY_FILE", str(input_hist))
    monkeypatch.setattr(utils, "OPTIMIZATION_HISTORY_FILE", str(opt_hist))
    monkeypatch.setattr(
        "post_optimizer.core.gepa_trainer.COMPILED_PROFILES_DIR", str(profiles_dir)
    )
    monkeypatch.setattr(utils, "fetch_openrouter_models", _mock_catalog)
    monkeypatch.setattr("post_optimizer.ui.app.fetch_openrouter_models", _mock_catalog)
    monkeypatch.setattr(
        "post_optimizer.ui.app.initialize_dspy", lambda *a, **kw: True
    )
    return settings_file


def test_apptest_paid_model_survives_reload_and_xss_is_escaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xss_payload = "<script>alert('xss')</script>"
    settings_file = _patch_app_env(
        tmp_path,
        monkeypatch,
        initial_settings={
            "selected_model": "openrouter/anthropic/claude-sonnet-4.5",
            "evaluator_model": "openrouter/anthropic/claude-sonnet-4.5",
            "adapter": "xml",
            "platform_id": "x_single",
            "active_platforms": ["x_single", "linkedin_post"],
            "free_models_only": False,
            "studio_mode": "lab",
        },
        initial_categories={
            "x_single": [
                {
                    "name": xss_payload,
                    "description": f"desc {xss_payload}",
                    "weight": 1.5,
                }
            ]
        },
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Paid model must remain intact on disk after initial load/refresh
    persisted = json.loads(settings_file.read_text(encoding="utf-8"))
    assert persisted["selected_model"] == "openrouter/anthropic/claude-sonnet-4.5"
    assert persisted["free_models_only"] is False

    # Sidebar category markdown must escape the script tag
    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    assert "<script>" not in sidebar_md
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in sidebar_md


def test_apptest_anchor_platform_switch_persists_to_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_file = _patch_app_env(
        tmp_path,
        monkeypatch,
        initial_settings={
            "selected_model": "openrouter/stub/free:free",
            "evaluator_model": "openrouter/stub/free:free",
            "adapter": "xml",
            "platform_id": "x_single",
            "active_platforms": ["x_single", "linkedin_post"],
            "free_models_only": True,
        },
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Select LinkedIn as Anchor Platform in sidebar
    anchor_select = next(
        sb for sb in at.sidebar.selectbox if "Anchor Platform" in sb.label
    )
    anchor_select.select("linkedin_post").run()
    assert not at.exception

    persisted = utils.load_settings()
    assert persisted["platform_id"] == "linkedin_post"
    assert (settings_file.parent / "post_optimizer.db").exists()


def test_apptest_deep_optimize_no_crash_and_error_persists_across_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_app_env(
        tmp_path,
        monkeypatch,
        initial_settings={
            "selected_model": "openrouter/stub/free:free",
            "evaluator_model": "openrouter/stub/free:free",
            "adapter": "xml",
            "platform_id": "x_single",
            "active_platforms": ["x_single", "linkedin_post"],
            "free_models_only": True,
        },
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Seed a completed Anchor post + Cascade draft so the '🔥 Deep Optimize' button renders
    at.session_state["best_content"] = "Original winning X post."
    at.session_state["optimizing_text"] = "Raw idea"
    at.session_state["cascade_drafts"] = [
        CascadeDraft(
            platform_id="linkedin_post",
            platform_label="LinkedIn — Post",
            kind="single",
            content="Seed LinkedIn draft from Cascade.",
            char_info="33/3000 chars",
        )
    ]
    at.run()
    assert not at.exception

    # Force OptimizationManager.run_optimization to raise an error on click so we verify BOTH:
    # 1. Deep Optimize does NOT throw StreamlitAPIException when populating main_text_input
    # 2. The error message survives finally: st.rerun() and renders visibly as st.error!
    with (
        patch("post_optimizer.ui.app.get_dspy_lm", return_value=MagicMock()),
        patch("post_optimizer.ui.app.get_evaluator_lm", return_value=MagicMock()),
        patch.object(
            OptimizationManager,
            "run_optimization",
            side_effect=RuntimeError("Simulated 429 OpenRouter limit"),
        ),
    ):
        deep_btn = next(b for b in at.button if b.key == "deep_opt_linkedin_post")
        deep_btn.click().run()

    assert not at.exception
    assert at.session_state["platform_id"] == "linkedin_post"
    assert at.session_state["main_text_input"] == "Seed LinkedIn draft from Cascade."
    error_texts = [e.value for e in at.error]
    assert any("Simulated 429 OpenRouter limit" in txt for txt in error_texts)
