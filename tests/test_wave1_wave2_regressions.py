"""Regression tests for Report 1 Wave 1 (Security & Transport) and Wave 2 (Core & UI Bugs)."""

import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Literal
from unittest.mock import MagicMock

import dspy
import pytest

from post_optimizer import utils
from post_optimizer.config.container import build_container
from post_optimizer.constants import DEFAULT_WORKSPACE_ID
from post_optimizer.core import (
    fact_extractor,
    gepa_trainer,
    optimizer_contract,
    prompt_formatting,
    repair,
)
from post_optimizer.core.ingest import IngestError
from post_optimizer.core.register_packs import get_register_pack
from post_optimizer.models import (
    CategoryConfig,
    CategoryEvaluation,
    EvaluationResult,
    GlossaryEntry,
    IngestedFactCandidate,
    IngestResult,
    OptimizationOutcome,
    PairwiseRunResult,
    TokenUsage,
    Workspace,
)
from post_optimizer.platforms import get_persona_preset, get_platform_profile
from post_optimizer.services import workspaces
from post_optimizer.services.ingest_service import (
    ALLOWED_INGEST_ROOTS_ENV,
    _validate_local_ingest_path,
)
from post_optimizer.transport import http_client
from post_optimizer.transport.mcp_stdio import (
    McpFramingError,
    StdioTransport,
    read_mcp_message,
)
from post_optimizer.ui.optimization_manager import OptimizationManager
from post_optimizer.ui.state.types import SessionStateLike


class _AttrDict(dict):
    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


# =============================================================================
# Wave 1: Security & Transport Hardening
# =============================================================================


def test_w1_ingest_resolves_symlinks_before_extension_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_env = tmp_path / "secret.env"
    secret_env.write_text("API_KEY=secret\n", encoding="utf-8")
    real_md = tmp_path / "real.md"
    real_md.write_text("# Valid Note\n", encoding="utf-8")

    # Deterministic check via Path.resolve monkeypatch (works even on Windows without symlink privileges)
    fake_link_bad = tmp_path / "notes.txt"
    fake_link_good = tmp_path / "alias.md"
    orig_resolve = Path.resolve

    def _patched_resolve(self: Path, strict: bool = False) -> Path:
        if self == fake_link_bad:
            return orig_resolve(secret_env, strict=strict)
        if self == fake_link_good:
            return orig_resolve(real_md, strict=strict)
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _patched_resolve)
    monkeypatch.delenv(ALLOWED_INGEST_ROOTS_ENV, raising=False)

    with pytest.raises(IngestError, match="Unsupported file type"):
        _validate_local_ingest_path(str(fake_link_bad))

    resolved = _validate_local_ingest_path(str(fake_link_good))
    assert resolved == orig_resolve(real_md)


def test_w1_ingest_allowed_roots_separator_only_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = tmp_path / "note.md"
    note.write_text("Hello world", encoding="utf-8")
    monkeypatch.setenv(ALLOWED_INGEST_ROOTS_ENV, f" {os.pathsep} {os.pathsep} ")

    with pytest.raises(IngestError, match="Access denied"):
        _validate_local_ingest_path(str(note))


def test_w1_http_client_pinned_connections_tolerate_missing_proxy_attr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = http_client._PinnedIPHTTPAdapter(["93.184.216.34"])
    http_pool_cls = adapter.poolmanager.pool_classes_by_scheme["http"]
    https_pool_cls = adapter.poolmanager.pool_classes_by_scheme["https"]

    sentinel_sock = object()
    called: List[str] = []

    def _fake_connect(conn: Any, pinned: Any) -> Any:
        called.append(type(conn).__name__)
        return sentinel_sock

    monkeypatch.setattr(http_client, "_connect_pinned_ips", _fake_connect)

    for pool_cls in (http_pool_cls, https_pool_cls):
        conn_cls: Any = getattr(pool_cls, "ConnectionCls")
        conn = object.__new__(conn_cls)
        # Simulate urllib3 1.26.x where `HTTPConnection` has no `proxy` attribute at all
        assert not hasattr(conn, "proxy") or getattr(conn, "proxy", None) is None
        res = conn_cls._new_conn(conn)
        assert res is sentinel_sock

    assert called == ["_PinnedHTTPConnection", "_PinnedHTTPSConnection"]


def test_w1_http_client_trust_env_disabled_by_default_and_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_trust_env: List[bool] = []

    class _FakeResp:
        status_code = 200
        headers = {"Content-Type": "text/plain"}
        content = b"hello world"

        def iter_content(self, chunk_size: int = 65536):
            yield self.content

        def close(self) -> None:
            pass

    class _FakeSession:
        def __init__(self) -> None:
            self.trust_env = True

        def mount(self, prefix: str, adapter: Any) -> None:
            pass

        def get(self, url: str, **kwargs: Any) -> Any:
            observed_trust_env.append(self.trust_env)
            return _FakeResp()

        def close(self) -> None:
            pass

    monkeypatch.setattr(http_client.requests, "Session", _FakeSession)
    monkeypatch.setattr(
        http_client,
        "_validate_and_resolve_public_url",
        lambda url, resolver=None: (url, ["93.184.216.34"]),
    )

    monkeypatch.delenv("POST_OPTIMIZER_INGEST_ALLOW_PROXY", raising=False)
    status, text, _ = http_client.safe_http_get("https://example.com/article")
    assert status == 200 and text == "hello world"
    assert observed_trust_env[-1] is False

    monkeypatch.setenv("POST_OPTIMIZER_INGEST_ALLOW_PROXY", "1")
    http_client.safe_http_get("https://example.com/article")
    assert observed_trust_env[-1] is True


def test_w1_ingest_ui_hides_raw_unexpected_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from post_optimizer.ui.views import ingest as ingest_view

    errors: List[str] = []

    class _Ctx:
        def __enter__(self) -> "_Ctx":
            return self

        def __exit__(self, *args: Any) -> Literal[False]:
            return False

    fake_st = SimpleNamespace(
        session_state=_AttrDict(use_cache=True, last_ingest_result=None),
        expander=lambda *a, **kw: _Ctx(),
        caption=lambda *a, **kw: None,
        columns=lambda spec: [_Ctx() for _ in range(len(spec) if isinstance(spec, list) else spec)],
        text_input=lambda *a, **kw: "https://example.com/doc",
        file_uploader=lambda *a, **kw: None,
        checkbox=lambda *a, **kw: False,
        button=lambda label, **kw: kw.get("key") == "run_ingest_btn",
        spinner=lambda *a, **kw: _Ctx(),
        error=lambda msg: errors.append(str(msg)),
        rerun=lambda: None,
    )
    monkeypatch.setattr(ingest_view, "st", fake_st)
    monkeypatch.setattr(
        ingest_view,
        "ingest_source",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("/secret/internal/path")),
    )

    ingest_view.render_ingest_panel(
        workspace=Workspace(id="default", name="Default"),
        gen_model="openrouter/test/m",
        adapter_key="xml",
        pricing_map={},
    )
    assert len(errors) == 1
    assert "/secret/internal/path" not in errors[0]
    assert "unexpected error" in errors[0].lower()


# =============================================================================
# Wave 2: Core, Data Integrity & UI Bugs
# =============================================================================


def test_w2_optimization_manager_single_shot_early_stopped_empty_and_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(utils, "DB_FILE", str(tmp_path / "opt_mgr.db"))

    def _make_state() -> _AttrDict:
        return _AttrDict(
            active_workspace_id=DEFAULT_WORKSPACE_ID,
            platform_categories={"x_single": [CategoryConfig(name="Clarity", weight=1.0)]},
            optimization_history=[],
            selected_model="openrouter/test/m:free",
            evaluator_model="openrouter/test/m:free",
            adapter="xml",
            best_content="Previous kept draft",
            candidate_content="",
            best_score=7.5,
            iteration_count=0,
            no_improvement_count=0,
            last_temperature=0.7,
            target_tweet_index=None,
            scores_history=[],
            run_token_usage=TokenUsage(),
            generator_inputs={},
            evaluator_inputs={},
            parallel_candidates=[],
            selected_angle_index=0,
            pairwise_matchups=[],
            last_error="",
            completion_message="",
            stop_requested=False,
            current_run_id=None,
        )

    # 1. Early-stopped empty single-shot must NOT jump progress to 1.0 or print Ready
    fake_state = _make_state()
    monkeypatch.setattr("post_optimizer.ui.optimization_manager.st.session_state", fake_state)
    monkeypatch.setattr("post_optimizer.ui.session_state_manager.st.session_state", fake_state)

    class _EarlyStoppedEmptyPairwise:
        def execute(self, input_text: str, **kwargs: Any) -> OptimizationOutcome:
            return OptimizationOutcome(
                best_content="",
                early_stopped=True,
                execution_mode="single_shot",
                strategy_label="Pairwise 3-Angle",
            )

    progress = MagicMock()
    OptimizationManager(_EarlyStoppedEmptyPairwise()).run_optimization(
        input_text="idea",
        platform=get_platform_profile("x_single"),
        iterations=2,
        patience=1,
        progress_placeholder=progress,
        status_placeholder=MagicMock(),
    )
    progress_calls = [call.args[0] for call in progress.progress.call_args_list]
    assert 1.0 not in progress_calls
    assert "Ready" not in fake_state.completion_message
    assert "stopped" in fake_state.completion_message.lower()

    # 2. Early-stopped partial single-shot keeps partial draft with Stopped early banner
    fake_state_2 = _make_state()
    monkeypatch.setattr("post_optimizer.ui.optimization_manager.st.session_state", fake_state_2)
    monkeypatch.setattr("post_optimizer.ui.session_state_manager.st.session_state", fake_state_2)

    class _EarlyStoppedPartialPairwise:
        def execute(self, input_text: str, **kwargs: Any) -> OptimizationOutcome:
            return OptimizationOutcome(
                best_content="Partial winning draft",
                early_stopped=True,
                execution_mode="single_shot",
                strategy_label="Pairwise 3-Angle",
            )

    OptimizationManager(_EarlyStoppedPartialPairwise()).run_optimization(
        input_text="idea",
        platform=get_platform_profile("x_single"),
        iterations=2,
        patience=1,
        progress_placeholder=MagicMock(),
        status_placeholder=MagicMock(),
    )
    assert fake_state_2.best_content == "Partial winning draft"
    assert "Stopped early" in fake_state_2.completion_message
    assert "Ready" not in fake_state_2.completion_message


def test_w2_optimization_manager_zero_steps_native_execute_and_empty_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(utils, "DB_FILE", str(tmp_path / "opt_mgr_zero.db"))

    def _make_state() -> _AttrDict:
        return _AttrDict(
            active_workspace_id=DEFAULT_WORKSPACE_ID,
            platform_categories={"x_single": [CategoryConfig(name="Clarity", weight=1.0)]},
            optimization_history=[],
            selected_model="openrouter/test/m:free",
            evaluator_model="openrouter/test/m:free",
            adapter="xml",
            best_content="",
            candidate_content="",
            best_score=0.0,
            iteration_count=0,
            no_improvement_count=0,
            last_temperature=0.7,
            target_tweet_index=None,
            scores_history=[],
            run_token_usage=TokenUsage(),
            generator_inputs={},
            evaluator_inputs={},
            parallel_candidates=[],
            selected_angle_index=0,
            pairwise_matchups=[],
            last_error="",
            completion_message="",
            stop_requested=False,
            current_run_id=None,
        )

    # 1. Native execute() with default execution_mode="iterative" and 0 on_step calls still finalizes
    state1 = _make_state()
    monkeypatch.setattr("post_optimizer.ui.optimization_manager.st.session_state", state1)
    monkeypatch.setattr("post_optimizer.ui.session_state_manager.st.session_state", state1)

    class _NativeNoStepsOpt:
        def execute(self, input_text: str, **kwargs: Any) -> OptimizationOutcome:
            return OptimizationOutcome(
                best_content="Direct native result",
                evaluation=EvaluationResult(
                    evaluations=[CategoryEvaluation(category="Clarity", reasoning="good", score=8)],
                    weights=[1.0],
                ),
            )

    OptimizationManager(_NativeNoStepsOpt()).run_optimization(
        input_text="idea",
        platform=get_platform_profile("x_single"),
        iterations=2,
        patience=1,
        progress_placeholder=MagicMock(),
        status_placeholder=MagicMock(),
    )
    assert state1.best_content == "Direct native result"
    assert "Ready" in state1.completion_message
    assert len(state1.optimization_history) == 1

    # 2. Truly empty iterative optimizer surfaces neutral error notice instead of silent freeze
    state2 = _make_state()
    monkeypatch.setattr("post_optimizer.ui.optimization_manager.st.session_state", state2)
    monkeypatch.setattr("post_optimizer.ui.session_state_manager.st.session_state", state2)

    class _EmptyIterOpt:
        def optimize(self, input_text: str):
            return iter(())

    OptimizationManager(_EmptyIterOpt()).run_optimization(
        input_text="idea",
        platform=get_platform_profile("x_single"),
        iterations=2,
        patience=1,
        progress_placeholder=MagicMock(),
        status_placeholder=MagicMock(),
    )
    assert "produced no steps" in state2.last_error


def test_w2_outcome_from_pairwise_result_strategy_label() -> None:
    early_stopped_pw = PairwiseRunResult(
        best_content="",
        candidates=[],
        generator_inputs={"strategy": "pairwise_3_angle_tournament"},
    )
    assert (
        optimizer_contract.outcome_from_pairwise_result(early_stopped_pw).strategy_label
        == "Pairwise 3-Angle"
    )

    legacy_candidates_pw = PairwiseRunResult(
        best_content="winner",
        candidates=[{"angle": "A", "draft": "winner"}],
        generator_inputs={},
    )
    assert (
        optimizer_contract.outcome_from_pairwise_result(legacy_candidates_pw).strategy_label
        == "Pairwise 3-Angle"
    )

    plain_single = PairwiseRunResult(best_content="single", candidates=[], generator_inputs={})
    assert (
        optimizer_contract.outcome_from_pairwise_result(plain_single).strategy_label
        == "Single-Shot"
    )


def test_w2_prompt_formatting_dialect_override_matching_vs_conflicting() -> None:
    egypt_pack = get_register_pack("egyptian_tech_builder")
    gulf_pack = get_register_pack("gulf_tech_business")
    assert egypt_pack is not None and gulf_pack is not None

    # 1. Matching dialect_override preserves Warmth Dial and pack warmth
    aligned_ctx = prompt_formatting.build_platform_context_note(
        get_platform_profile("x_single"),
        get_persona_preset("tech_practitioner"),
        language="ar",
        arabic_dialect="egyptian_colloquial",
        register_pack=egypt_pack,
        warmth_level="educated_egyptian",
        dialect_override="egyptian_colloquial",
    )
    assert "Warmth / Register Dial" in aligned_ctx
    assert "warmth=educated_egyptian" in aligned_ctx

    # 2. Conflicting dialect_override suppresses BOTH Warmth Dial and contradictory pack warmth_override
    conflict_ctx = prompt_formatting.build_platform_context_note(
        get_platform_profile("x_single"),
        get_persona_preset("tech_practitioner"),
        language="ar",
        arabic_dialect="gulf_colloquial",
        register_pack=gulf_pack,
        warmth_level="formal_calm",
        dialect_override="egyptian_colloquial",
    )
    assert "Warmth / Register Dial" not in conflict_ctx
    assert "warmth=formal_calm" not in conflict_ctx


def test_w2_glossary_arabic_normalization_dedup_and_vault_edit_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = build_container(db_path=str(tmp_path / "gl.db"), data_dir=tmp_path)

    # Service-level Arabic orthographic dedup + variant preservation when variants=None
    first = workspaces.add_glossary_entry(
        source="إنتاجية",
        target="شغل أسرع",
        variants=["انتاجيه", "الإنتاجية"],
        priority=90,
        container=c,
    )
    second = workspaces.add_glossary_entry(
        source="انتاجية",  # Alef without hamza -> same normalized key
        target="إنجاز حقيقي",
        variants=None,
        priority=85,
        container=c,
    )
    all_rows = workspaces.list_glossary(DEFAULT_WORKSPACE_ID, container=c)
    assert len(all_rows) == 1
    assert second.id == first.id
    assert all_rows[0].target == "إنجاز حقيقي"
    assert all_rows[0].variants == ["انتاجيه", "الإنتاجية"]

    # UI vault.py quick-update preserves variants, while explicit Edit mode clears variants
    from post_optimizer.ui.views import vault as vault_view

    saved_entries: List[GlossaryEntry] = []

    class _Ctx:
        def __enter__(self) -> "_Ctx":
            return self

        def __exit__(self, *args: Any) -> Literal[False]:
            return False

    ws = Workspace(id="default", name="Default")
    existing_item = GlossaryEntry(
        id=42,
        workspace_id="default",
        source="إنتاجية",
        target="شغل أسرع",
        variants=["انتاجيه"],
        kind="prefer_arabic",
        priority=90,
    )

    def _run_vault_save(editing_id: Any, variants_input: str) -> GlossaryEntry:
        saved_entries.clear()
        state = _AttrDict(glossary_entries=[existing_item])
        if editing_id is not None:
            state[f"_editing_gl_id_{ws.id}"] = editing_id

        def _text_input(label: str, **kw: Any) -> str:
            key = kw.get("key", "")
            if key.startswith("gl_source_"):
                return "انتاجية"
            if key.startswith("gl_target_"):
                return "إنجاز"
            if key.startswith("gl_variants_"):
                return variants_input
            return ""

        fake_st = SimpleNamespace(
            session_state=state,
            subheader=lambda *a, **kw: None,
            markdown=lambda *a, **kw: None,
            caption=lambda *a, **kw: None,
            divider=lambda *a, **kw: None,
            info=lambda *a, **kw: None,
            warning=lambda *a, **kw: None,
            columns=lambda spec: [_Ctx() for _ in range(len(spec) if isinstance(spec, list) else spec)],
            container=lambda **kw: _Ctx(),
            selectbox=lambda *a, **kw: kw["options"][0],
            text_area=lambda *a, **kw: "",
            text_input=_text_input,
            slider=lambda *a, **kw: kw.get("value", 80),
            button=lambda label, **kw: kw.get("key") == f"gl_save_btn_{ws.id}",
            rerun=lambda: None,
        )
        def _save_entry(entry: GlossaryEntry) -> GlossaryEntry:
            saved_entries.append(entry)
            return entry

        monkeypatch.setattr(vault_view, "st", fake_st)
        monkeypatch.setattr(vault_view, "upsert_glossary_entry", _save_entry)
        monkeypatch.setattr(vault_view, "list_glossary", lambda wid: list(saved_entries))
        vault_view.render_fact_vault_tab(ws, facts=[], glossary_entries=[existing_item])
        assert len(saved_entries) == 1
        return saved_entries[0]

    quick_saved = _run_vault_save(editing_id=None, variants_input="")
    assert quick_saved.id == 42
    assert quick_saved.variants == ["انتاجيه"]

    edit_cleared = _run_vault_save(editing_id=42, variants_input="")
    assert edit_cleared.id == 42
    assert edit_cleared.variants == []


def test_w2_sidebar_create_workspace_sanitizes_stale_pack_and_handles_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py")
    db_file = tmp_path / "sidebar_stale_pack.db"
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)

    def _mock_catalog(free_only: bool = False) -> Dict[str, str]:
        return {"Claude Sonnet 4.5": "openrouter/anthropic/claude-sonnet-4.5"}

    monkeypatch.setattr(utils, "DB_FILE", str(db_file))
    monkeypatch.setattr("post_optimizer.core.gepa_trainer.COMPILED_PROFILES_DIR", str(profiles_dir))
    monkeypatch.setattr("post_optimizer.ui.app.fetch_openrouter_models", _mock_catalog)
    monkeypatch.setattr(
        "post_optimizer.ui.app.cached_openrouter_catalog",
        lambda free_only=False: (_mock_catalog(free_only), {}),
    )
    monkeypatch.setattr("post_optimizer.ui.app.initialize_dspy", lambda *a, **kw: True)

    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Inject stale deleted register_pack_id while in English mode and create workspace
    at.session_state["language"] = "en"
    at.session_state["register_pack_id"] = "deleted_ghost_pack"
    name_in = next(ti for ti in at.sidebar.text_input if ti.key == "new_workspace_name_input")
    name_in.set_value("Clean Brand").run()
    create_btn = next(b for b in at.sidebar.button if b.key == "create_workspace_btn")
    create_btn.click().run()
    assert not at.exception
    assert at.session_state["active_workspace_id"] == "clean_brand"

    # Also verify ValueError from create_workspace is rendered via st.error instead of crashing
    monkeypatch.setattr(
        "post_optimizer.ui.sidebar.create_workspace",
        lambda *a, **kw: (_ for _ in ()).throw(ValueError("Register pack 'bad' not found.")),
    )
    name_in2 = next(ti for ti in at.sidebar.text_input if ti.key == "new_workspace_name_input")
    name_in2.set_value("Will Fail").run()
    create_btn2 = next(b for b in at.sidebar.button if b.key == "create_workspace_btn")
    create_btn2.click().run()
    assert not at.exception
    assert any("Register pack 'bad' not found." in e.value for e in at.sidebar.error)


def test_w2_composer_request_stop_clears_running_and_preserves_partial_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from post_optimizer.ui.tabs import composer as composer_tab

    captured_on_click: List[Any] = []

    class _Ctx:
        def __enter__(self) -> "_Ctx":
            return self

        def __exit__(self, *args: Any) -> Literal[False]:
            return False

    fake_state = _AttrDict(
        optimization_running=True,
        stop_requested=False,
        optimizing_text="",  # Avoid entering execution block during capture
        best_content="Partial draft to keep",
        completion_message="",
        last_error="",
        iteration_count=1,
        best_score=7.8,
        no_improvement_count=0,
        last_temperature=0.7,
        run_token_usage=TokenUsage(prompt_tokens=100, completion_tokens=50),
        input_history=[],
        input_text_area="idea",
        scores_history=[],
        cascade_drafts=[],
        optimization_history=[],
        route_recommendation=None,
        polish_draft=False,
        platform_categories={"x_single": [CategoryConfig(name="Clarity", weight=1.0)]},
    )

    def _button(label: str, **kw: Any) -> bool:
        if kw.get("key") == "stop_optimization_btn" and kw.get("on_click"):
            captured_on_click.append(kw["on_click"])
        return False

    fake_st = SimpleNamespace(
        session_state=fake_state,
        subheader=lambda *a, **kw: None,
        markdown=lambda *a, **kw: None,
        caption=lambda *a, **kw: None,
        info=lambda *a, **kw: None,
        warning=lambda *a, **kw: None,
        error=lambda *a, **kw: None,
        success=lambda *a, **kw: None,
        selectbox=lambda *a, **kw: "",
        text_area=lambda *a, **kw: "idea",
        checkbox=lambda *a, **kw: False,
        expander=lambda *a, **kw: _Ctx(),
        columns=lambda spec: [_Ctx() for _ in range(len(spec) if isinstance(spec, list) else spec)],
        button=_button,
        empty=lambda: MagicMock(),
        rerun=lambda: None,
    )
    monkeypatch.setattr(composer_tab, "st", fake_st)
    monkeypatch.setattr(composer_tab, "list_voice_profile_records", lambda **kw: [])
    monkeypatch.setattr(composer_tab, "render_voice_nudge_banner", lambda *a, **kw: None)
    monkeypatch.setattr(composer_tab, "render_ingest_section", lambda cfg: None)
    monkeypatch.setattr(composer_tab, "render_route_recommendation", lambda rec: None)
    monkeypatch.setattr(composer_tab, "render_telemetry_strip", lambda **kw: None)
    monkeypatch.setattr(composer_tab, "render_saved_results_history", lambda *a, **kw: None)

    cfg = SimpleNamespace(
        studio_mode="creator",
        active_workspace=Workspace(id="default", name="Default"),
        active_platform=get_platform_profile("x_single"),
        active_platforms=["x_single"],
        active_persona=get_persona_preset("tech_practitioner"),
        output_language="auto",
        arabic_dialect="egyptian_colloquial",
        warmth_level="",
        gen_model="openrouter/test/m",
        eval_model="openrouter/test/m",
        adapter_key="xml",
        optimization_strategy="pairwise",
        voice_strategy="dynamic_few_shot",
        active_compiled_voice=False,
        use_parallel=True,
        enable_streaming=False,
        iterations=2,
        patience=1,
        pricing_map={},
        profile_info=SimpleNamespace(exists=False),
    )
    deps = SimpleNamespace(
        get_dspy_lm=MagicMock(),
        get_evaluator_lm=MagicMock(),
        persist_current_settings=MagicMock(),
    )

    composer_tab.render_composer_tab(
        cfg,  # type: ignore[arg-type]
        deps,  # type: ignore[arg-type]
        fact_vault_text="",
        banned_phrases=[],
        workspace_glossary=[],
        active_register_pack=None,
    )
    assert len(captured_on_click) == 1
    captured_on_click[0]()
    assert fake_state.stop_requested is True
    assert fake_state.optimization_running is False
    assert fake_state.best_content == "Partial draft to keep"
    assert "stopped by user" in fake_state.completion_message.lower()


def test_w2_mcp_stdio_negative_content_length_and_closed_stream_value_error() -> None:
    # 1. Negative Content-Length is recoverable so subsequent valid frame still executes
    valid_req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode("utf-8")
    stream_in = io.BytesIO(
        b"Content-Length: -5\r\n\r\n"
        + f"Content-Length: {len(valid_req)}\r\n\r\n".encode("ascii")
        + valid_req
    )
    stream_out = io.BytesIO()
    transport = StdioTransport(stream_in, stream_out, max_bytes=1024)
    transport.serve(lambda msg: {"jsonrpc": "2.0", "id": msg["id"], "result": {"ok": True}})

    out_text = stream_out.getvalue().decode("utf-8")
    assert '"code": -32700' in out_text
    assert '"ok": true' in out_text

    # 2. Oversized Content-Length remains non-recoverable
    with pytest.raises(McpFramingError) as exc_info:
        read_mcp_message(io.BytesIO(b"Content-Length: 9999\r\n\r\n"), max_bytes=1024)
    assert exc_info.value.recoverable is False

    # 3. Plain ValueError from a closed stream terminates serve() instead of infinite loop
    closed_in = io.BytesIO(b"")
    closed_in.close()
    closed_out = io.BytesIO()
    StdioTransport(closed_in, closed_out).serve(lambda msg: None)
    assert '"code": -32700' in closed_out.getvalue().decode("utf-8")


def test_w2_sqlite_run_repo_and_export_tolerate_corrupt_and_non_dict_json(
    tmp_path: Path,
) -> None:
    c = build_container(db_path=str(tmp_path / "corrupt_runs.db"), data_dir=tmp_path)
    with c.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO runs (
                workspace_id, platform_id, input_text, ai_best_output,
                tokens_json, cost_usd, models_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                DEFAULT_WORKSPACE_ID,
                "x_single",
                "test idea",
                '"clean post"',
                "{corrupt-json",
                0.01,
                "[]",  # Valid JSON but non-dict
                "2026-12-29 00:00:00",
            ),
        )

    runs = c.runs.list_runs(DEFAULT_WORKSPACE_ID)
    assert len(runs) == 1
    assert runs[0].total_tokens == 0
    assert runs[0].best_score == 0.0

    exported = c.exporter.export_all_to_dict()
    assert len(exported["runs"]) == 1
    assert exported["runs"][0]["total_tokens"] == 0


def test_w2_fact_extractor_preserves_usage_on_failure() -> None:
    class _StubLM:
        model = "openrouter/test/m"

        def __init__(self) -> None:
            self.history: List[Dict[str, Any]] = []

    lm = _StubLM()

    class _FailingExtractor:
        last_usage = TokenUsage()

        def __call__(self, *, title: str, source_text: str) -> Any:
            lm.history.append(
                {
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 30,
                        "total_tokens": 150,
                    },
                    "cost": 0.002,
                }
            )
            raise ValueError("adapter parse failure")

    base = IngestResult(
        source_type="markdown",
        source_ref="note.md",
        title="Note",
        raw_text="Price is $20/mo",
        summary="Price is $20/mo",
        extracted_facts=[
            IngestedFactCandidate(category="Pricing & Offers", content="Price is $20/mo")
        ],
    )
    enriched = fact_extractor.enrich_ingest_with_lm(
        base,
        lm=lm,
        extractor=_FailingExtractor(),  # type: ignore[arg-type]
    )
    assert enriched.usage.total_tokens == 150
    assert enriched.usage.cost_usd == pytest.approx(0.002)
    assert len(enriched.extracted_facts) == 1
    assert any("AI fact refinement failed" in w for w in enriched.warnings)


def test_w2_repair_single_and_multi_capture_usage_when_predictor_raises() -> None:
    class _CopyableLM:
        model = "openrouter/test/m"

        def __init__(self) -> None:
            self.history: List[Dict[str, Any]] = []
            self.kwargs: Dict[str, Any] = {"temperature": 0.7}

        def copy(self, **kwargs: Any) -> "_CopyableLM":
            child = _CopyableLM()
            child.kwargs = {**self.kwargs, **kwargs}
            return child

    def _failing_predictor(**kwargs: Any) -> Any:
        dspy.settings.lm.history.append(
            {
                "usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 20,
                    "total_tokens": 100,
                },
                "cost": 0.001,
            }
        )
        raise ValueError("parse failed after LM call")

    ex = dspy.Example(platform_rules="rules", content="draft").with_inputs(
        "platform_rules", "content"
    )
    lm1 = _CopyableLM()
    _, _, val1, usage1 = repair.repair_single_draft(
        predictor=_failing_predictor,
        ex=ex,
        prof=get_platform_profile("x_single"),
        context_key="platform_rules",
        output_field="adapted_content",
        feedback="Fix length",
        active_lm=lm1,
    )
    assert val1.is_valid is False
    assert usage1.total_tokens == 100

    lm2 = _CopyableLM()
    _, _, val2, usage2 = repair.repair_multi_draft(
        predictor=_failing_predictor,
        ex=ex,
        prof=get_platform_profile("x_thread"),
        context_key="platform_rules",
        per_item_budget=273,
        feedback="Fix parts",
        active_lm=lm2,
    )
    assert val2.is_valid is False
    assert usage2.total_tokens == 100


def test_w2_gepa_delete_compiled_profile_respects_custom_base_dir(
    tmp_path: Path,
) -> None:
    custom_dir = tmp_path / "custom_profiles"
    custom_dir.mkdir(parents=True, exist_ok=True)
    prof_path = Path(
        gepa_trainer.get_profile_path(
            "x_single", workspace_id="default", base_dir=str(custom_dir)
        )
    )
    meta_path = Path(
        gepa_trainer._get_meta_path(
            "x_single", workspace_id="default", base_dir=str(custom_dir)
        )
    )
    prof_path.write_text('{"instructions": "ok"}', encoding="utf-8")
    meta_path.write_text('{"mode": "x_single"}', encoding="utf-8")

    removed = gepa_trainer.delete_compiled_profile(
        "x_single",
        workspace_id="default",
        sync_db=False,
        base_dir=str(custom_dir),
    )
    assert removed is True
    assert not prof_path.exists()
    assert not meta_path.exists()


def test_w2_session_state_like_accepts_dict_structurally() -> None:
    backing: Dict[str, Any] = {"k": 1}
    state: SessionStateLike = backing
    assert "k" in state
    assert state["k"] == 1
    assert state.get("missing", 42) == 42
    state["k"] = 2
    assert backing["k"] == 2
