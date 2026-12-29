"""Regression tests for Report 1 follow-up remediation (Waves A, B, and C)."""

import logging
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Literal
from unittest.mock import MagicMock

import dspy
import pytest

from post_optimizer import cli, utils
from post_optimizer import db as db_mod
from post_optimizer.config import paths as config_paths
from post_optimizer.config.container import build_container
from post_optimizer.constants import DEFAULT_WORKSPACE_ID, GLOSSARY_KINDS
from post_optimizer.controllers.mcp.server import PostOptimizerMCPServer
from post_optimizer.core import (
    fact_extractor,
    gepa_trainer,
    glossary,
    optimizer_contract,
    prompt_formatting,
    register_packs,
    repair,
    router,
)
from post_optimizer.models import (
    CategoryEvaluation,
    EvaluationResult,
    GlossaryEntry,
    IngestedFactCandidate,
    IngestResult,
    OptimizationOutcome,
    OptimizationRecord,
    PairwiseRunResult,
    TokenUsage,
    Workspace,
)
from post_optimizer.platforms import (
    PLATFORM_ALIASES,
    get_persona_preset,
    get_platform_profile,
)
from post_optimizer.repositories.errors import StorageError
from post_optimizer.repositories.protocols import UNSET, UnsetType
from post_optimizer.repositories.sqlite.connection import (
    SqliteConnectionManager,
    reset_initialized_db_cache,
)
from post_optimizer.services import ingest_service, runs, workspaces
from post_optimizer.shared import html_renderers
from post_optimizer.transport import http_client
from post_optimizer.ui import optimization_manager
from post_optimizer.ui.state.run_state import RunStateController
from post_optimizer.ui.views import vault as vault_view


class _AttrDict(dict):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class _Ctx:
    def __enter__(self) -> "_Ctx":
        return self

    def __exit__(self, *args: Any) -> Literal[False]:
        return False


# =============================================================================
# Wave A: Vault Edit Mode, Collision Guard, Delete Reset & Glossary Dedup
# =============================================================================


def test_r1_vault_edit_mode_cancel_collision_delete_and_partial_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = Workspace(id="default", name="Default")
    item_a = GlossaryEntry(
        id=10,
        workspace_id="default",
        source="docker compose",
        target="Docker Compose",
        variants=["دوكر كومبوز"],
        kind="keep_english",
        priority=95,
    )
    item_b = GlossaryEntry(
        id=20,
        workspace_id="default",
        source="إنتاجية",
        target="شغل أسرع",
        variants=["انتاجيه"],
        kind="prefer_arabic",
        priority=85,
    )

    def _make_fake_st(
        state: _AttrDict,
        *,
        click_key: str,
        src_val: str = "",
        tgt_val: str = "",
        var_val: str = "",
        warnings_out: List[str],
        markdown_out: List[str],
    ) -> SimpleNamespace:
        def _text_input(label: str, **kw: Any) -> str:
            key = kw.get("key", "")
            if key.startswith("gl_source_"):
                return src_val
            if key.startswith("gl_target_"):
                return tgt_val
            if key.startswith("gl_variants_"):
                return var_val
            return ""

        return SimpleNamespace(
            session_state=state,
            subheader=lambda *a, **kw: None,
            markdown=lambda text, **kw: markdown_out.append(str(text)),
            caption=lambda *a, **kw: None,
            divider=lambda *a, **kw: None,
            info=lambda *a, **kw: None,
            warning=lambda msg, **kw: warnings_out.append(str(msg)),
            columns=lambda spec: [
                _Ctx() for _ in range(len(spec) if isinstance(spec, list) else spec)
            ],
            container=lambda **kw: _Ctx(),
            selectbox=lambda *a, **kw: kw["options"][0],
            text_area=lambda *a, **kw: "",
            text_input=_text_input,
            slider=lambda *a, **kw: kw.get("value", 80),
            button=lambda label, **kw: kw.get("key") == click_key,
            rerun=lambda: None,
        )

    # 1. Partial prefill dict hydrates safely with defaults (no KeyError)
    partial_state = _AttrDict(
        glossary_entries=[item_a, item_b],
        **{f"_prefill_gl_form_{ws.id}": {"id": 10, "source": "docker compose"}},
    )
    warnings_1: List[str] = []
    md_1: List[str] = []
    monkeypatch.setattr(
        vault_view,
        "st",
        _make_fake_st(
            partial_state, click_key="", warnings_out=warnings_1, markdown_out=md_1
        ),
    )
    vault_view.render_fact_vault_tab(ws, facts=[], glossary_entries=[item_a, item_b])
    assert partial_state[f"gl_source_{ws.id}"] == "docker compose"
    assert partial_state[f"gl_target_{ws.id}"] == ""
    assert partial_state[f"gl_kind_{ws.id}"] == GLOSSARY_KINDS[0]
    assert partial_state[f"gl_priority_{ws.id}"] == 80
    assert any("Edit glossary term" in m for m in md_1)

    # 2. Rename collision while editing A to match B's normalized source blocks overwrite
    saved_calls: List[GlossaryEntry] = []
    collision_state = _AttrDict(
        glossary_entries=[item_a, item_b],
        **{f"_editing_gl_id_{ws.id}": 10},
    )
    warnings_2: List[str] = []
    md_2: List[str] = []
    monkeypatch.setattr(
        vault_view,
        "st",
        _make_fake_st(
            collision_state,
            click_key=f"gl_save_btn_{ws.id}",
            src_val="انتاجية",  # normalizes to item_b ("إنتاجية")
            tgt_val="Overwrite Attempt",
            warnings_out=warnings_2,
            markdown_out=md_2,
        ),
    )
    monkeypatch.setattr(
        vault_view, "upsert_glossary_entry", lambda e: saved_calls.append(e) or e
    )
    vault_view.render_fact_vault_tab(ws, facts=[], glossary_entries=[item_a, item_b])
    assert saved_calls == []
    assert any("already exists" in w for w in warnings_2)

    # 3. Cancel Edit queues form reset and exits edit mode without saving
    cancel_state = _AttrDict(
        glossary_entries=[item_a, item_b],
        **{
            f"_editing_gl_id_{ws.id}": 10,
            f"gl_kind_{ws.id}": "keep_english",
            f"gl_priority_{ws.id}": 95,
        },
    )
    monkeypatch.setattr(
        vault_view,
        "st",
        _make_fake_st(
            cancel_state,
            click_key=f"gl_cancel_edit_btn_{ws.id}",
            warnings_out=[],
            markdown_out=[],
        ),
    )
    vault_view.render_fact_vault_tab(ws, facts=[], glossary_entries=[item_a, item_b])
    assert cancel_state.get(f"_clear_gl_form_{ws.id}") is True

    # Next render applies full reset (including kind, priority, and _editing_gl_id)
    monkeypatch.setattr(
        vault_view,
        "st",
        _make_fake_st(cancel_state, click_key="", warnings_out=[], markdown_out=[]),
    )
    vault_view.render_fact_vault_tab(ws, facts=[], glossary_entries=[item_a, item_b])
    assert f"_editing_gl_id_{ws.id}" not in cancel_state
    assert cancel_state[f"gl_kind_{ws.id}"] == GLOSSARY_KINDS[0]
    assert cancel_state[f"gl_priority_{ws.id}"] == 80

    # 4. Deleting the currently-edited entry queues _clear_gl_form_{ws}
    deleted_ids: List[int] = []
    del_state = _AttrDict(
        glossary_entries=[item_a, item_b],
        **{f"_editing_gl_id_{ws.id}": 10},
    )
    monkeypatch.setattr(
        vault_view,
        "st",
        _make_fake_st(
            del_state,
            click_key=f"gl_del_{ws.id}_10",
            warnings_out=[],
            markdown_out=[],
        ),
    )
    monkeypatch.setattr(
        vault_view, "delete_glossary_entry", lambda eid: deleted_ids.append(eid) or True
    )
    monkeypatch.setattr(vault_view, "list_glossary", lambda wid: [item_b])
    vault_view.render_fact_vault_tab(ws, facts=[], glossary_entries=[item_a, item_b])
    assert deleted_ids == [10]
    assert f"_editing_gl_id_{ws.id}" not in del_state
    assert del_state.get(f"_clear_gl_form_{ws.id}") is True


def test_r1_glossary_dedup_collapse_metadata_preservation_and_merge_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "gl_meta.db"
    c = build_container(db_path=str(db_file), data_dir=tmp_path)

    # Seed two legacy duplicate rows with same normalized source and different priorities
    hi = c.knowledge.upsert_glossary_entry(
        GlossaryEntry(
            workspace_id=DEFAULT_WORKSPACE_ID,
            source="إنتاجية",
            target="إنجاز سريع",
            variants=["انتاجيه"],
            kind="brand_term",
            priority=92,
        )
    )
    lo = c.knowledge.upsert_glossary_entry(
        GlossaryEntry(
            workspace_id=DEFAULT_WORKSPACE_ID,
            source="انتاجية",
            target="قديم منخفض",
            variants=[],
            kind="prefer_arabic",
            priority=40,
        )
    )
    assert hi.id != lo.id

    # merge_glossary_entries keeps highest-priority workspace duplicate (not trailing lo)
    ws_rows = c.knowledge.list_glossary(DEFAULT_WORKSPACE_ID)
    merged = glossary.merge_glossary_entries(pack_entries=[], workspace_entries=ws_rows)
    assert len(merged) == 1
    assert merged[0].target == "إنجاز سريع"
    assert merged[0].priority == 92

    # Service dedup collapses duplicates AND preserves kind/priority/variants when omitted
    updated = workspaces.add_glossary_entry(
        source="انتاجية",
        target="شغل أذكى",
        container=c,
    )
    remaining = c.knowledge.list_glossary(DEFAULT_WORKSPACE_ID)
    assert len(remaining) == 1
    assert updated.id == hi.id
    assert remaining[0].kind == "brand_term"
    assert remaining[0].priority == 92
    assert remaining[0].variants == ["انتاجيه"]
    assert remaining[0].target == "شغل أذكى"

    # MCP tool & CLI add also preserve metadata when optional fields are omitted
    monkeypatch.setattr(utils, "DB_FILE", str(db_file))
    mcp_res = PostOptimizerMCPServer._tool_add_glossary_entry(
        {"source": "إنتاجية", "target": "نتيجة واضحة"}
    )
    assert mcp_res["kind"] == "brand_term"
    assert mcp_res["priority"] == 92
    assert mcp_res["variants"] == ["انتاجيه"]

    rc = cli.main(
        ["glossary", "add", "--source", "انتاجية", "--target", "إنجاز عملي", "--json"]
    )
    assert rc == 0
    after_cli = c.knowledge.list_glossary(DEFAULT_WORKSPACE_ID)
    assert len(after_cli) == 1
    assert after_cli[0].kind == "brand_term"
    assert after_cli[0].priority == 92
    assert after_cli[0].variants == ["انتاجيه"]


# =============================================================================
# Wave B: Prompt Formatting, Repair Usage, Fact Extractor, SSOT & Manager
# =============================================================================


def test_r1_prompt_formatting_compatible_vs_conflicting_dialect_override() -> None:
    egypt_pack = register_packs.get_register_pack("egyptian_tech_builder")
    gulf_pack = register_packs.get_register_pack("gulf_tech_business")
    assert egypt_pack is not None and gulf_pack is not None

    # 1. Compatible regional colloquial override keeps user's tuned warmth dial
    compat_ctx = prompt_formatting.build_platform_context_note(
        get_platform_profile("x_single"),
        get_persona_preset("tech_practitioner"),
        language="ar",
        arabic_dialect="gulf_colloquial",
        register_pack=gulf_pack,
        warmth_level="warm_brand",
        dialect_override="egyptian_colloquial",
    )
    assert "Warmth / Register Dial" in compat_ctx
    assert "warmth=warm_brand" in compat_ctx

    # 2. Conflicting MSA override with Egyptian pack omits pack warmth completely (no leak)
    conflict_msa_ctx = prompt_formatting.build_platform_context_note(
        get_platform_profile("x_single"),
        get_persona_preset("tech_practitioner"),
        language="ar",
        arabic_dialect="egyptian_colloquial",
        register_pack=egypt_pack,
        warmth_level=None,
        dialect_override="formal_msa",
    )
    assert "Warmth / Register Dial" not in conflict_msa_ctx
    assert "warmth=educated_egyptian" not in conflict_msa_ctx
    assert f"Active Register Pack: {egypt_pack.name} (id={egypt_pack.id})." in conflict_msa_ctx


def test_r1_repair_happy_path_collects_history_usage_and_cached_calls() -> None:
    class _CopyableLM:
        model = "openrouter/test/m"

        def __init__(self) -> None:
            self.history: List[Dict[str, Any]] = []
            self.kwargs: Dict[str, Any] = {"temperature": 0.7}

        def copy(self, **kwargs: Any) -> "_CopyableLM":
            child = _CopyableLM()
            child.kwargs = {**self.kwargs, **kwargs}
            return child

    lm = _CopyableLM()

    def _single_predictor(**kwargs: Any) -> Any:
        dspy.settings.lm.history.append(
            {
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
                "cost": 0.0015,
                "cache_hit": True,
            }
        )
        # Prediction intentionally has no get_lm_usage() (simulating track_usage=False)
        return SimpleNamespace(adapted_content="Clean valid post.", visual_suggestion="")

    ex = dspy.Example(platform_rules="rules", content="draft").with_inputs(
        "platform_rules", "content"
    )
    text, _, val, usage = repair.repair_single_draft(
        predictor=_single_predictor,
        ex=ex,
        prof=get_platform_profile("x_single"),
        context_key="platform_rules",
        output_field="adapted_content",
        feedback="trim",
        active_lm=lm,
    )
    assert val.is_valid
    assert text == "Clean valid post."
    assert usage.cached_calls == 1

    def _multi_predictor(**kwargs: Any) -> Any:
        dspy.settings.lm.history.append(
            {
                "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
                "cost": 0.002,
            }
        )
        return SimpleNamespace(parts=["Part one here.", "Part two here."], visual_suggestion="")

    parts, _, val_m, usage_m = repair.repair_multi_draft(
        predictor=_multi_predictor,
        ex=ex,
        prof=get_platform_profile("x_thread"),
        context_key="platform_rules",
        per_item_budget=273,
        feedback="fix parts",
        active_lm=lm,
    )
    assert val_m.is_valid
    assert len(parts) == 2
    assert usage_m.total_tokens == 80
    assert usage_m.cost_usd == pytest.approx(0.002)


def test_r1_fact_extractor_ignores_stale_last_usage_on_failure() -> None:
    class _StubLM:
        model = "openrouter/test/m"

        def __init__(self) -> None:
            self.history: List[Dict[str, Any]] = []

    class _ReusedFailingExtractor:
        def __init__(self) -> None:
            self.last_usage = TokenUsage(
                prompt_tokens=999, completion_tokens=111, total_tokens=1110, calls=1, cost_usd=0.5
            )

        def __call__(self, title: str, source_text: str) -> Any:
            raise RuntimeError("failed before LM call")

    base = IngestResult(
        source_type="markdown",
        source_ref="note.md",
        title="Note",
        raw_text="Body text",
        summary="Deterministic summary",
        extracted_facts=[
            IngestedFactCandidate(category="Product & Features", content="Fast builds")
        ],
    )
    res = fact_extractor.enrich_ingest_with_lm(
        base,
        lm=_StubLM(),  # type: ignore[arg-type]
        extractor=_ReusedFailingExtractor(),  # type: ignore[arg-type]
    )
    assert res.usage.total_tokens == 0
    assert res.usage.cost_usd == 0.0
    assert any("AI fact refinement failed" in w for w in res.warnings)


def test_r1_ssot_constants_router_aliases_and_gepa_empty_base_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. PAIRWISE_STRATEGY SSOT
    res = PairwiseRunResult(
        best_content="",
        winner_index=0,
        candidates=[],
        generator_inputs={"strategy": optimizer_contract.PAIRWISE_STRATEGY},
    )
    assert (
        optimizer_contract.outcome_from_pairwise_result(res).strategy_label
        == "Pairwise 3-Angle"
    )

    # 2. router.normalize_platform_id consumes PLATFORM_ALIASES dynamically
    monkeypatch.setitem(PLATFORM_ALIASES, "li_legacy", "linkedin_post")
    assert router.normalize_platform_id("li_legacy", ["linkedin_post"]) == "linkedin_post"

    # 3. gepa_trainer.delete_compiled_profile passes base_dir="" through consistently
    monkeypatch.chdir(tmp_path)
    p = gepa_trainer.get_profile_path("x_single", base_dir="")
    Path(p).write_text("{}", encoding="utf-8")
    assert Path(p).exists()
    assert gepa_trainer.delete_compiled_profile("x_single", sync_db=False, base_dir="") is True
    assert not Path(p).exists()


def test_r1_optimization_manager_error_propagation_empty_guard_and_run_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    platform = get_platform_profile("x_single")

    def _build_state() -> _AttrDict:
        return _AttrDict(
            best_content="",
            candidate_content="",
            best_score=0.0,
            iteration_count=0,
            no_improvement_count=0,
            last_temperature=0.7,
            target_tweet_index=None,
            run_token_usage=TokenUsage(),
            generator_inputs={},
            evaluator_inputs={},
            scores_history=[],
            parallel_candidates=[],
            selected_angle_index=0,
            pairwise_matchups=[],
            completion_message="",
            last_error="",
            stop_requested=False,
            optimization_running=False,
            platform_categories={},
            optimization_history=[],
            selected_model="m",
            evaluator_model="m",
            adapter="xml",
            active_workspace_id="default",
        )

    # 1. Early stop + empty content still propagates outcome.last_error
    state1 = _build_state()
    monkeypatch.setattr(optimization_manager, "st", SimpleNamespace(session_state=state1))
    monkeypatch.setattr(
        optimization_manager.SessionStateManager,
        "run",
        classmethod(lambda cls: RunStateController(state1)),
    )

    class _EarlyStopWithErrorOpt:
        def execute(self, input_text: str, **kw: Any) -> OptimizationOutcome:
            return OptimizationOutcome(
                best_content="",
                early_stopped=True,
                last_error="Angle #2 timed out",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, calls=1),
                execution_mode="single_shot",
            )

    mgr1 = optimization_manager.OptimizationManager(_EarlyStopWithErrorOpt())
    mgr1.run_optimization("idea", platform, 2, 1, MagicMock(), MagicMock())
    assert state1.last_error == "Angle #2 timed out"
    assert state1.completion_message == optimization_manager.stopped_by_user_message(platform)
    assert state1.run_token_usage.total_tokens == 15

    # 2. steps_seen == 0 with empty content + non-None evaluation does NOT emit false Ready banner
    state2 = _build_state()
    monkeypatch.setattr(optimization_manager, "st", SimpleNamespace(session_state=state2))
    monkeypatch.setattr(
        optimization_manager.SessionStateManager,
        "run",
        classmethod(lambda cls: RunStateController(state2)),
    )

    class _EvalOnlyEmptyOpt:
        def execute(self, input_text: str, **kw: Any) -> OptimizationOutcome:
            return OptimizationOutcome(
                best_content="",
                evaluation=EvaluationResult(
                    evaluations=[CategoryEvaluation(category="Clarity", reasoning="ok", score=8)],
                    weights=[1.0],
                ),
                execution_mode="iterative",
            )

    mgr2 = optimization_manager.OptimizationManager(_EvalOnlyEmptyOpt())
    mgr2.run_optimization("idea", platform, 2, 1, MagicMock(), MagicMock())
    assert state2.completion_message == ""
    assert "no steps" in state2.last_error.lower()

    # 3. RunStateController request_stop / acknowledge_stop / prepare_new_execution
    st3 = _build_state()
    st3.optimization_running = True
    ctrl = RunStateController(st3)
    ctrl.request_stop("stopped")
    assert st3.stop_requested is True
    assert st3.optimization_running is False
    assert st3.completion_message == "stopped"
    ctrl.acknowledge_stop()
    assert st3.stop_requested is False
    st3.stop_requested = True
    ctrl.prepare_new_execution()
    assert st3.stop_requested is False


# =============================================================================
# Wave C: SQLite Defensive Coercions, Schema Probe, Transport, Renderers & Paths
# =============================================================================


def test_r1_sqlite_defensive_coercions_missing_index_probe_and_corrupt_db(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "hardened.db"
    c = build_container(db_path=str(db_path), data_dir=tmp_path)

    # 1. Corrupt field types in runs/fact_vault/glossary_entries never abort reads or export
    run_id = c.runs.add_run(
        OptimizationRecord(
            workspace_id=DEFAULT_WORKSPACE_ID,
            timestamp="2026-12-29 00:00:00",
            platform_id="x_single",
            input_text="idea",
            best_output="output",
            best_score=8.5,
            iterations_run=1,
            generator_model="openrouter/test/gen",
            evaluator_model="openrouter/test/eval",
            categories=["Clarity"],
        ),
        workspace_id=DEFAULT_WORKSPACE_ID,
    )
    with c.db.transaction() as conn:
        conn.execute(
            """
            UPDATE runs
            SET tokens_json = '{"total_tokens": "bad"}',
                models_json = '{"best_score": "N/A", "iterations_run": "oops", "categories": "not_list"}',
                cost_usd = 'not_a_float'
            WHERE id = ?
            """,
            (run_id,),
        )
        conn.execute(
            """
            INSERT INTO fact_vault (workspace_id, category, content, banned_phrases_json, updated_at)
            VALUES (?, 'Product & Features', 'Fact', '{bad_json', '2026-12-29 00:00:00')
            """,
            (DEFAULT_WORKSPACE_ID,),
        )
        conn.execute(
            """
            INSERT INTO glossary_entries (workspace_id, source, target, variants_json, kind, priority, updated_at)
            VALUES (?, 'api', 'API', '{bad_json', 'keep_english', 80, '2026-12-29 00:00:00')
            """,
            (DEFAULT_WORKSPACE_ID,),
        )

    loaded_runs = c.runs.list_runs(DEFAULT_WORKSPACE_ID)
    assert len(loaded_runs) == 1
    assert loaded_runs[0].best_score == 0.0
    assert loaded_runs[0].iterations_run == 1
    assert loaded_runs[0].categories == []
    assert loaded_runs[0].total_tokens == 0
    assert loaded_runs[0].cost_usd == 0.0
    assert c.knowledge.list_facts(DEFAULT_WORKSPACE_ID)[0].banned_phrases == []
    assert c.knowledge.list_glossary(DEFAULT_WORKSPACE_ID)[0].variants == []
    assert len(c.exporter.export_all_to_dict()["runs"]) == 1

    # 2. Missing current index triggers full schema init instead of false fast-path return
    with c.db.transaction() as conn:
        conn.execute("DROP INDEX idx_runs_ws_id")
    reset_initialized_db_cache(str(db_path))
    SqliteConnectionManager(str(db_path), ensure_schema=True)
    with sqlite3.connect(str(db_path)) as check_conn:
        idx_row = check_conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_runs_ws_id'"
        ).fetchone()
    assert idx_row is not None

    # 3. Corrupt non-SQLite file raises StorageError (not raw sqlite3.DatabaseError)
    corrupt_path = tmp_path / "corrupt.db"
    corrupt_path.write_bytes(b"definitely not a valid sqlite database header!!")
    with pytest.raises(StorageError):
        SqliteConnectionManager(str(corrupt_path), ensure_schema=True)

    # 4. Typed UnsetType works cleanly through services/runs, Database, and utils
    assert isinstance(UNSET, UnsetType)
    assert UnsetType() is UNSET
    assert repr(UNSET) == "UNSET"
    assert runs.update_run_feedback(run_id, outcome_tag="winner", container=c) is True
    assert db_mod.Database(str(db_path)).update_run_feedback(run_id, outcome_tag=UNSET) is True


def test_r1_http_client_proxy_warning_ca_bundle_and_renderer_and_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # 1. http_client: applies REQUESTS_CA_BUNDLE when trust_env=False and warns when proxy enabled
    seen_sessions: List[Any] = []

    class _FakeResp:
        status_code = 200
        headers: Dict[str, str] = {}

        def iter_content(self, chunk_size: int = 65536) -> Any:
            yield b"ok"

        def close(self) -> None:
            pass

    class _FakeSession:
        def __init__(self) -> None:
            self.trust_env = True
            self.verify: Any = True
            seen_sessions.append(self)

        def mount(self, prefix: str, adapter: Any) -> None:
            pass

        def get(self, url: str, **kw: Any) -> _FakeResp:
            return _FakeResp()

        def close(self) -> None:
            pass

    monkeypatch.setattr(http_client.requests, "Session", _FakeSession)
    fake_resolver = lambda host, port: [(2, 1, 6, "", ("93.184.216.34", port))]  # noqa: E731

    ca_file = str(tmp_path / "corp-ca.pem")
    monkeypatch.delenv("POST_OPTIMIZER_INGEST_ALLOW_PROXY", raising=False)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", ca_file)
    status, text, _ = http_client.safe_http_get(
        "https://example.com/doc", resolver=fake_resolver
    )
    assert status == 200 and text == "ok"
    assert seen_sessions[-1].trust_env is False
    assert seen_sessions[-1].verify == ca_file

    monkeypatch.setenv("POST_OPTIMIZER_INGEST_ALLOW_PROXY", "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:8080")
    with caplog.at_level(logging.WARNING, logger=http_client.__name__):
        http_client.safe_http_get("https://example.com/doc", resolver=fake_resolver)
    assert seen_sessions[-1].trust_env is True
    assert any("bypass IP-pinned DNS-rebinding defense" in r.message for r in caplog.records)

    # 2. _combined_phrase_regex handles empty tuple, deduplicates, and sorts longest-first
    empty_re = html_renderers._combined_phrase_regex(())
    assert empty_re.search("anything at all") is None
    assert html_renderers._combined_phrase_regex.cache_info().maxsize == 16
    ordered_re = html_renderers._combined_phrase_regex(("game", "game-changer", "game"))
    m = ordered_re.search("This is a game-changer today")
    assert m is not None and m.group(0).lower() == "game-changer"

    # 3. _expand falls back gracefully on RuntimeError
    class _BrokenHomePath(Path):
        def expanduser(self) -> "_BrokenHomePath":
            raise RuntimeError("Could not determine home directory.")

    broken = _BrokenHomePath("~/.env")
    assert config_paths._expand(broken) is broken

    # 4. Symlink pointing outside allowed ingest roots reports resolved target clearly
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    secret_file = outside / "secret.md"
    secret_file.write_text("# Secret", encoding="utf-8")
    link_path = allowed / "sneaky.md"
    try:
        os.symlink(secret_file, link_path)
    except OSError:
        pytest.skip("OS does not permit creating symlinks without elevated privileges")

    monkeypatch.setenv("POST_OPTIMIZER_ALLOWED_INGEST_ROOTS", str(allowed))
    with pytest.raises(ingest_service.IngestError) as exc_info:
        ingest_service._validate_local_ingest_path(str(link_path))
    assert "resolves to" in str(exc_info.value)
    assert str(secret_file.resolve()) in str(exc_info.value)
