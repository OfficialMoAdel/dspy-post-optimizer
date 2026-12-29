"""Regression tests for all verified fixes from review-report1.log (Report 1)."""

import inspect
import json
import logging
import math
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Literal
from unittest.mock import MagicMock

import pytest

from post_optimizer import utils
from post_optimizer.config.container import build_container
from post_optimizer.constants import DEFAULT_WORKSPACE_ID, GLOSSARY_KINDS
from post_optimizer.controllers.cli.parser import build_parser
from post_optimizer.controllers.mcp.server import PostOptimizerMCPServer
from post_optimizer.core import fact_extractor, glossary
from post_optimizer.models import (
    GlossaryEntry,
    IngestResult,
    OptimizationOutcome,
    OptimizationRecord,
    TokenUsage,
    VoiceProfileRecord,
    Workspace,
)
from post_optimizer.platforms import get_platform_profile
from post_optimizer.repositories.sqlite import connection as conn_mod
from post_optimizer.repositories.sqlite import run_repo as run_repo_mod
from post_optimizer.services import workspaces
from post_optimizer.shared import html_renderers
from post_optimizer.transport import http_client
from post_optimizer.ui import optimization_manager
from post_optimizer.ui.state.run_state import RunStateController
from post_optimizer.ui.tabs import composer as composer_tab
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
# SQLite Defensive Parsing, Schema Ordering & Cleanup Hardening (F4, F5, F12, F13, F14, F19, F20, F21)
# =============================================================================


def test_f19_f20_sqlite_invalid_utf8_blob_reads_and_export(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db_path = tmp_path / "blob_corrupt.db"
    c = build_container(db_path=str(db_path), data_dir=tmp_path)

    run_id = c.runs.add_run(
        OptimizationRecord(
            workspace_id=DEFAULT_WORKSPACE_ID,
            timestamp="2026-12-29 10:00:00",
            platform_id="x_single",
            input_text="idea",
            best_output="draft",
            best_score=7.5,
            iterations_run=1,
            generator_model="m1",
            evaluator_model="m2",
            categories=["Clarity"],
        ),
        workspace_id=DEFAULT_WORKSPACE_ID,
    )
    c.voice_profiles.upsert_voice_profile(
        VoiceProfileRecord(
            workspace_id=DEFAULT_WORKSPACE_ID,
            platform_id="x_single",
            dialect="professional_modern",
            strategy="gepa",
            artifact_path="data/compiled_profiles/x_single.json",
            val_metrics={"score": 0.9},
            trained_on_count=5,
        )
    )

    bad_blob = b"\xff\xfe\xfd"
    with c.db.transaction() as conn:
        conn.execute(
            "UPDATE workspaces SET active_platforms_json = ? WHERE id = ?",
            (bad_blob, DEFAULT_WORKSPACE_ID),
        )
        conn.execute(
            "UPDATE runs SET tokens_json = ?, models_json = ? WHERE id = ?",
            (bad_blob, bad_blob, run_id),
        )
        conn.execute(
            "INSERT INTO fact_vault (workspace_id, category, content, banned_phrases_json, updated_at) "
            "VALUES (?, 'Product & Features', 'Fact', ?, '2026-12-29 10:00:00')",
            (DEFAULT_WORKSPACE_ID, bad_blob),
        )
        conn.execute(
            "INSERT INTO glossary_entries (workspace_id, source, target, variants_json, kind, priority, updated_at) "
            "VALUES (?, 'api', 'API', ?, 'keep_english', 80, '2026-12-29 10:00:00')",
            (DEFAULT_WORKSPACE_ID, bad_blob),
        )
        conn.execute(
            "UPDATE voice_profiles SET val_metrics_json = ? WHERE workspace_id = ?",
            (bad_blob, DEFAULT_WORKSPACE_ID),
        )
        conn.execute(
            "INSERT OR REPLACE INTO app_settings (key, value_json, updated_at) "
            "VALUES ('corrupt_blob_key', ?, '2026-12-29 10:00:00')",
            (bad_blob,),
        )

    with caplog.at_level(logging.WARNING):
        ws_list = c.workspaces.list_workspaces()
        ws_one = c.workspaces.get_workspace(DEFAULT_WORKSPACE_ID)
        facts = c.knowledge.list_facts(DEFAULT_WORKSPACE_ID)
        gl = c.knowledge.list_glossary(DEFAULT_WORKSPACE_ID)
        loaded_runs = c.runs.list_runs(DEFAULT_WORKSPACE_ID)
        vps = c.voice_profiles.list_voice_profiles(DEFAULT_WORKSPACE_ID)
        exported_dict = c.exporter.export_all_to_dict()
        exported_json = c.exporter.export_all_to_json()

    assert ws_list[0].active_platforms == []
    assert ws_one is not None and ws_one.active_platforms == []
    assert facts[0].banned_phrases == []
    assert gl[0].variants == []
    assert len(loaded_runs) == 1
    assert loaded_runs[0].total_tokens == 0
    assert loaded_runs[0].best_score == 0.0
    assert vps[0].val_metrics == {}
    assert "corrupt_blob_key" not in exported_dict["settings"]
    assert json.loads(exported_json)["schema_version"] == conn_mod.SCHEMA_VERSION
    assert any("Skipping malformed JSON" in rec.message for rec in caplog.records)


def test_f12_f21_safe_int_and_safe_float_guard_bool_and_non_finite(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        assert run_repo_mod._safe_float(True, 0.0, "test.bool_float") == 0.0
        assert run_repo_mod._safe_float(float("nan"), 0.0, "test.nan") == 0.0
        assert run_repo_mod._safe_float(float("inf"), 0.0, "test.inf") == 0.0
        assert run_repo_mod._safe_float(float("-inf"), 0.0, "test.ninf") == 0.0
        assert run_repo_mod._safe_float("3.25", 0.0, "test.ok") == 3.25

        assert run_repo_mod._safe_int(True, 1, "test.bool_int") == 1
        assert run_repo_mod._safe_int(float("inf"), 1, "test.inf_int") == 1
        assert run_repo_mod._safe_int(float("-inf"), 1, "test.ninf_int") == 1
        assert run_repo_mod._safe_int(float("nan"), 1, "test.nan_int") == 1
        assert run_repo_mod._safe_int("7", 1, "test.ok_int") == 7

    db_path = tmp_path / "non_finite.db"
    c = build_container(db_path=str(db_path), data_dir=tmp_path)
    run_id = c.runs.add_run(
        OptimizationRecord(
            workspace_id=DEFAULT_WORKSPACE_ID,
            timestamp="2026-12-29 10:00:00",
            platform_id="x_single",
            input_text="idea",
            best_output="draft",
            best_score=8.0,
            iterations_run=2,
            generator_model="m1",
            evaluator_model="m2",
            categories=["Clarity"],
        ),
        workspace_id=DEFAULT_WORKSPACE_ID,
    )
    with c.db.transaction() as conn:
        conn.execute(
            """
            UPDATE runs
            SET tokens_json = '{"total_tokens": Infinity}',
                models_json = '{"best_score": NaN, "iterations_run": Infinity, "categories": ["Clarity", true, {"k": 1}, NaN, 42]}',
                cost_usd = 'NaN'
            WHERE id = ?
            """,
            (run_id,),
        )
        conn.execute(
            "INSERT OR REPLACE INTO app_settings (key, value_json, updated_at) "
            "VALUES ('bad_nan_setting', 'NaN', '2026-12-29 10:00:00')"
        )

    loaded = c.runs.list_runs(DEFAULT_WORKSPACE_ID)[0]
    assert loaded.total_tokens == 0
    assert loaded.best_score == 0.0 and math.isfinite(loaded.best_score)
    assert loaded.iterations_run == 1
    assert loaded.cost_usd == 0.0 and math.isfinite(loaded.cost_usd)
    assert loaded.categories == ["Clarity", "42"]

    raw_export = c.exporter.export_all_to_json()

    def _reject_non_standard_constant(token: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON token emitted: {token}")

    parsed_export = json.loads(raw_export, parse_constant=_reject_non_standard_constant)
    assert parsed_export["settings"]["bad_nan_setting"] is None


def test_f5_f14_safe_json_str_list_warns_on_non_list_and_drops_non_scalars_and_bools(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db_path = tmp_path / "str_list.db"
    c = build_container(db_path=str(db_path), data_dir=tmp_path)
    with c.db.transaction() as conn:
        conn.execute(
            "INSERT INTO fact_vault (workspace_id, category, content, banned_phrases_json, updated_at) "
            "VALUES (?, 'Product & Features', 'F1', '{}', '2026-12-29 10:00:00')",
            (DEFAULT_WORKSPACE_ID,),
        )
        conn.execute(
            "INSERT INTO glossary_entries (workspace_id, source, target, variants_json, kind, priority, updated_at) "
            "VALUES (?, 'docker', 'Docker', '[\"ok\", true, false, {\"a\": 1}, [1, 2], null, 123, Infinity]', "
            "'keep_english', 85, '2026-12-29 10:00:00')",
            (DEFAULT_WORKSPACE_ID,),
        )

    with caplog.at_level(logging.WARNING):
        facts = c.knowledge.list_facts(DEFAULT_WORKSPACE_ID)
        entries = c.knowledge.list_glossary(DEFAULT_WORKSPACE_ID)

    assert facts[0].banned_phrases == []
    assert entries[0].variants == ["ok", "123"]
    assert any("Expected JSON array" in rec.message for rec in caplog.records)
    assert any("non-scalar or non-finite" in rec.message for rec in caplog.records)


def test_f4_f13_schema_drops_before_creates_and_default_connect_preserves_pragma_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert set(conn_mod._LEGACY_INDEX_NAMES).isdisjoint(conn_mod._REQUIRED_INDEX_NAMES)
    first_create_pos = conn_mod._SCHEMA_SQL.index("CREATE INDEX IF NOT EXISTS")
    for legacy_name in conn_mod._LEGACY_INDEX_NAMES:
        drop_stmt = f"DROP INDEX IF EXISTS {legacy_name};"
        assert drop_stmt in conn_mod._SCHEMA_SQL
        assert conn_mod._SCHEMA_SQL.index(drop_stmt) < first_create_pos

    class _FailingConn:
        row_factory: Any = None

        def execute(self, sql: str) -> Any:
            raise sqlite3.OperationalError("pragma boom")

        def close(self) -> None:
            raise RuntimeError("close boom")

    monkeypatch.setattr(conn_mod.sqlite3, "connect", lambda *a, **kw: _FailingConn())
    mgr = conn_mod.SqliteConnectionManager(
        str(tmp_path / "fail.db"), ensure_schema=False
    )
    with pytest.raises(sqlite3.OperationalError, match="pragma boom"):
        mgr.default_connect(set_wal=True)


# =============================================================================
# Glossary Dedup, Protocol Independence, Kind Preservation, MCP, CLI & Pack Merge
# (F6, F7, F15, F16, F17, F18, F22, F23)
# =============================================================================


def test_f22_f15_f16_glossary_unsorted_repo_winner_selection_kind_and_variant_merge(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _UnsortedKnowledgeRepo:
        def __init__(self, rows: List[GlossaryEntry]) -> None:
            self._rows = list(rows)
            self.deleted_ids: List[int] = []

        def list_facts(self, workspace_id: str) -> List[Any]:
            return []

        def upsert_fact(self, entry: Any) -> Any:
            return entry

        def delete_fact(self, fact_id: int) -> bool:
            return False

        def list_glossary(self, workspace_id: str) -> List[GlossaryEntry]:
            return [r for r in self._rows if r.workspace_id == workspace_id]

        def upsert_glossary_entry(self, entry: GlossaryEntry) -> GlossaryEntry:
            for i, row in enumerate(self._rows):
                if row.id == entry.id:
                    self._rows[i] = entry
                    return entry
            self._rows.append(entry)
            return entry

        def delete_glossary_entry(self, entry_id: int) -> bool:
            before = len(self._rows)
            self._rows = [r for r in self._rows if r.id != entry_id]
            if len(self._rows) < before:
                self.deleted_ids.append(entry_id)
                return True
            return False

    low_dup = GlossaryEntry(
        id=1,
        workspace_id=DEFAULT_WORKSPACE_ID,
        source="انتاجية",
        target="قديم",
        variants=["v_low", "V_HIGH"],
        kind="prefer_arabic",
        priority=30,
    )
    high_winner = GlossaryEntry(
        id=2,
        workspace_id=DEFAULT_WORKSPACE_ID,
        source="إنتاجية",
        target="إنجاز سريع",
        variants=["v_high"],
        kind="brand_term",
        priority=95,
    )
    # Intentionally unsorted: low-priority duplicate appears FIRST (index 0)
    fake_knowledge = _UnsortedKnowledgeRepo([low_dup, high_winner])
    fake_ws_repo = SimpleNamespace(
        get_workspace=lambda wid: Workspace(id=wid, name="Default")
    )
    fake_container: Any = SimpleNamespace(
        workspaces=fake_ws_repo,
        knowledge=fake_knowledge,
    )

    with caplog.at_level(logging.INFO, logger=workspaces.__name__):
        saved = workspaces.add_glossary_entry(
            source="انتاجية",
            target="إنجاز أذكى",
            kind="not_a_real_kind",
            variants=None,
            container=fake_container,
        )

    assert saved.id == 2
    assert saved.kind == "brand_term"
    assert saved.priority == 95
    assert saved.variants == ["v_high", "v_low"]
    assert fake_knowledge.deleted_ids == [1]
    assert len(fake_knowledge.list_glossary(DEFAULT_WORKSPACE_ID)) == 1
    assert any("Collapsed 1 legacy duplicate" in rec.message for rec in caplog.records)

    # Explicit empty variants=[] clears variants cleanly instead of preserving old ones
    cleared = workspaces.add_glossary_entry(
        source="إنتاجية",
        target="إنجاز أذكى",
        kind="",
        variants=[],
        container=fake_container,
    )
    assert cleared.id == 2
    assert cleared.kind == "brand_term"
    assert cleared.variants == []


def test_f6_f7_mcp_add_glossary_entry_blank_zero_bool_and_non_list_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "mcp_gl.db"
    c = build_container(db_path=str(db_file), data_dir=tmp_path)
    monkeypatch.setattr(utils, "DB_FILE", str(db_file))

    c.knowledge.upsert_glossary_entry(
        GlossaryEntry(
            workspace_id=DEFAULT_WORKSPACE_ID,
            source="إنتاجية",
            target="إنجاز",
            variants=["انتاجيه"],
            kind="brand_term",
            priority=92,
        )
    )

    # Blank strings for optional kind & priority preserve existing rule metadata
    res_blank = PostOptimizerMCPServer._tool_add_glossary_entry(
        {
            "source": "انتاجية",
            "target": "شغل أذكى",
            "kind": "   ",
            "priority": "",
        }
    )
    assert res_blank["kind"] == "brand_term"
    assert res_blank["priority"] == 92
    assert res_blank["variants"] == ["انتاجيه"]

    # Explicit numeric 0 is NOT treated as blank/None (clamps to 1 rather than keeping 92)
    res_zero = PostOptimizerMCPServer._tool_add_glossary_entry(
        {"source": "إنتاجية", "target": "شغل أذكى", "priority": 0}
    )
    assert res_zero["priority"] == 1

    # Boolean priority and non-list variants raise clean ValueError
    with pytest.raises(ValueError, match="not a boolean"):
        PostOptimizerMCPServer._tool_add_glossary_entry(
            {"source": "إنتاجية", "target": "شغل أذكى", "priority": True}
        )
    with pytest.raises(ValueError, match="list of strings"):
        PostOptimizerMCPServer._tool_add_glossary_entry(
            {"source": "إنتاجية", "target": "شغل أذكى", "variants": "دوكر, حاويات"}
        )


def test_f17_cli_glossary_priority_bounds_and_clean_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    ns_min = parser.parse_args(
        ["glossary", "add", "--source", "a", "--target", "b", "--priority", "1"]
    )
    ns_max = parser.parse_args(
        ["glossary", "add", "--source", "a", "--target", "b", "--priority", "100"]
    )
    assert ns_min.priority == 1
    assert ns_max.priority == 100

    for bad in ("0", "500"):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(
                ["glossary", "add", "--source", "a", "--target", "b", "--priority", bad]
            )
        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert "between 1 and 100" in err
        assert "50, 51, 52" not in err


def test_f18_merge_glossary_entries_pack_duplicates_keep_highest_priority() -> None:
    pack_hi = GlossaryEntry(
        source="إنتاجية",
        target="إنجاز",
        kind="prefer_arabic",
        priority=95,
    )
    pack_lo = GlossaryEntry(
        source="انتاجية",
        target="قديم",
        kind="prefer_arabic",
        priority=40,
    )
    merged_pack_only = glossary.merge_glossary_entries(
        pack_entries=[pack_hi, pack_lo],
        workspace_entries=[],
    )
    assert len(merged_pack_only) == 1
    assert merged_pack_only[0].priority == 95
    assert merged_pack_only[0].target == "إنجاز"

    # Workspace override still beats highest-priority pack entry
    ws_override = GlossaryEntry(
        source="انتاجية",
        target="تخصيص العميل",
        kind="brand_term",
        priority=50,
    )
    merged_with_ws = glossary.merge_glossary_entries(
        pack_entries=[pack_hi, pack_lo],
        workspace_entries=[ws_override],
    )
    assert len(merged_with_ws) == 1
    assert merged_with_ws[0].target == "تخصيص العميل"


def test_f23_vault_ui_shows_match_notice_selects_highest_priority_and_collapses_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = Workspace(id="default", name="Default")
    low_dup = GlossaryEntry(
        id=1,
        workspace_id="default",
        source="انتاجية",
        target="قديم",
        variants=["old_v"],
        kind="prefer_arabic",
        priority=40,
    )
    high_row = GlossaryEntry(
        id=2,
        workspace_id="default",
        source="إنتاجية",
        target="إنجاز سريع",
        variants=["hi_v"],
        kind="brand_term",
        priority=95,
    )

    state = _AttrDict(glossary_entries=[low_dup, high_row])
    info_msgs: List[str] = []
    saved_entries: List[GlossaryEntry] = []
    deleted_ids: List[int] = []

    def _text_input(label: str, **kw: Any) -> str:
        key = kw.get("key", "")
        if key.startswith("gl_source_"):
            return "انتاجية"
        if key.startswith("gl_target_"):
            return "إنجاز جديد"
        return ""

    fake_st = SimpleNamespace(
        session_state=state,
        subheader=lambda *a, **kw: None,
        markdown=lambda *a, **kw: None,
        caption=lambda *a, **kw: None,
        divider=lambda *a, **kw: None,
        info=lambda msg, **kw: info_msgs.append(str(msg)),
        warning=lambda *a, **kw: None,
        columns=lambda spec: [
            _Ctx() for _ in range(len(spec) if isinstance(spec, list) else spec)
        ],
        container=lambda **kw: _Ctx(),
        selectbox=lambda *a, **kw: kw["options"][0],
        text_area=lambda *a, **kw: "",
        text_input=_text_input,
        slider=lambda *a, **kw: kw.get("value", 80),
        button=lambda label, **kw: kw.get("key") == f"gl_save_btn_{ws.id}",
        rerun=lambda: None,
    )

    monkeypatch.setattr(vault_view, "st", fake_st)
    monkeypatch.setattr(
        vault_view,
        "upsert_glossary_entry",
        lambda e: saved_entries.append(e) or e,
    )
    monkeypatch.setattr(
        vault_view,
        "delete_glossary_entry",
        lambda eid: deleted_ids.append(eid) or True,
    )
    monkeypatch.setattr(
        vault_view, "list_glossary", lambda wid: list(saved_entries)
    )

    # Pass unsorted list (low_dup before high_row)
    vault_view.render_fact_vault_tab(ws, facts=[], glossary_entries=[low_dup, high_row])

    assert any(
        "brand_term" in m and "priority 95" in m and "duplicate" in m
        for m in info_msgs
    )
    assert len(saved_entries) == 1
    assert saved_entries[0].id == 2
    assert saved_entries[0].variants == ["hi_v", "old_v"]
    assert saved_entries[0].kind == GLOSSARY_KINDS[0]
    assert deleted_ids == [1]


# =============================================================================
# Renderer, Transport, Composer, OptimizationManager & FactExtractor (F3, F8, F9, F10, F11)
# =============================================================================


def test_f8_html_renderers_shared_normalize_and_cache_contract() -> None:
    norm = html_renderers._normalize_phrases(["  game ", "game-changer", "GAME", ""])
    assert norm == ("game-changer", "game")
    assert html_renderers._combined_phrase_regex.cache_info().maxsize == 16
    pat = html_renderers._combined_phrase_regex(("game", "game-changer", "GAME"))
    m = pat.search("This is a game-changer.")
    assert m is not None and m.group(0).lower() == "game-changer"

    rendered, matched = html_renderers.render_ai_slop_highlighted_html(
        "This is a game-changer.", extra_phrases=["game", "game-changer"]
    )
    assert "slop-mark" in rendered
    assert any(p.lower() == "game-changer" for p in matched)


def test_f3_http_client_proxy_warning_dedupes_per_config_and_resets_on_change(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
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

        def mount(self, prefix: str, adapter: Any) -> None:
            pass

        def get(self, url: str, **kw: Any) -> _FakeResp:
            return _FakeResp()

        def close(self) -> None:
            pass

    monkeypatch.setattr(http_client.requests, "Session", _FakeSession)
    monkeypatch.setattr(http_client, "_LAST_WARNED_PROXY_SIG", None)
    fake_resolver = lambda host, port: [(2, 1, 6, "", ("93.184.216.34", port))]  # noqa: E731

    scheme = "https"
    mock_host = "mock-public-ingest.test"
    proxy_a = "http" + "://proxy1.corp.test:8080"
    proxy_b = "http" + "://proxy2.corp.test:8080"

    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("POST_OPTIMIZER_INGEST_ALLOW_PROXY", "1")
    monkeypatch.setenv("HTTPS_PROXY", proxy_a)

    with caplog.at_level(logging.WARNING, logger=http_client.__name__):
        http_client.safe_http_get(f"{scheme}://{mock_host}/doc-1", resolver=fake_resolver)
        http_client.safe_http_get(f"{scheme}://{mock_host}/doc-2", resolver=fake_resolver)
        warnings_same = [
            r for r in caplog.records if "bypass IP-pinned DNS-rebinding defense" in r.message
        ]
        assert len(warnings_same) == 1

        # Changing proxy config emits a fresh warning once
        monkeypatch.setenv("HTTPS_PROXY", proxy_b)
        http_client.safe_http_get(f"{scheme}://{mock_host}/doc-3", resolver=fake_resolver)
        warnings_changed = [
            r for r in caplog.records if "bypass IP-pinned DNS-rebinding defense" in r.message
        ]
        assert len(warnings_changed) == 2

        # Disabling then re-enabling proxy emits a fresh warning
        monkeypatch.delenv("POST_OPTIMIZER_INGEST_ALLOW_PROXY", raising=False)
        http_client.safe_http_get(f"{scheme}://{mock_host}/doc-4", resolver=fake_resolver)
        monkeypatch.setenv("POST_OPTIMIZER_INGEST_ALLOW_PROXY", "1")
        http_client.safe_http_get(f"{scheme}://{mock_host}/doc-5", resolver=fake_resolver)
        warnings_reenabled = [
            r for r in caplog.records if "bypass IP-pinned DNS-rebinding defense" in r.message
        ]
        assert len(warnings_reenabled) == 3


def test_f9_composer_uses_session_state_manager_run_accessor() -> None:
    assert not hasattr(composer_tab, "RunStateController")
    src = inspect.getsource(composer_tab)
    assert "SessionStateManager.run(st.session_state).acknowledge_stop()" in src
    assert "SessionStateManager.run(st.session_state).request_stop(" in src


def test_f10_optimization_manager_record_empty_outcome_preserves_distinct_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    platform = get_platform_profile("x_single")

    def _run_case(outcome: OptimizationOutcome) -> _AttrDict:
        state = _AttrDict(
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
            completion_message="stale banner",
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
        monkeypatch.setattr(optimization_manager, "st", SimpleNamespace(session_state=state))
        monkeypatch.setattr(
            optimization_manager.SessionStateManager,
            "run",
            classmethod(lambda cls: RunStateController(state)),
        )

        class _Opt:
            def execute(self, input_text: str, **kw: Any) -> OptimizationOutcome:
                return outcome

        mgr = optimization_manager.OptimizationManager(_Opt())
        mgr.run_optimization("idea", platform, 2, 1, MagicMock(), MagicMock())
        return state

    st_single_stop = _run_case(
        OptimizationOutcome(
            best_content="",
            early_stopped=True,
            execution_mode="single_shot",
        )
    )
    assert st_single_stop.completion_message == optimization_manager.stopped_by_user_message(platform)

    st_iter_stop = _run_case(
        OptimizationOutcome(
            best_content="",
            early_stopped=True,
            last_error="rate limit",
            usage=TokenUsage(prompt_tokens=5, completion_tokens=3, total_tokens=8, calls=1),
            execution_mode="iterative",
        )
    )
    assert "stopped before first step" in st_iter_stop.completion_message.lower()
    assert st_iter_stop.last_error == "rate limit"
    assert st_iter_stop.run_token_usage.total_tokens == 8

    st_single_empty = _run_case(
        OptimizationOutcome(best_content="", execution_mode="single_shot")
    )
    assert st_single_empty.completion_message == ""
    assert "empty output" in st_single_empty.last_error.lower()

    st_iter_empty = _run_case(
        OptimizationOutcome(best_content="", execution_mode="iterative")
    )
    assert st_iter_empty.completion_message == ""
    assert "no steps" in st_iter_empty.last_error.lower()


def test_f11_fact_extractor_fresh_usage_helper_on_success_and_error() -> None:
    stale = TokenUsage(prompt_tokens=99, completion_tokens=1, total_tokens=100, calls=1)

    class _StaleFailExtractor:
        def __init__(self) -> None:
            self.last_usage = stale

        def __call__(self, title: str, source_text: str) -> Any:
            raise RuntimeError("boom")

    class _FreshOkExtractor:
        def __init__(self) -> None:
            self.last_usage = stale

        def __call__(self, title: str, source_text: str) -> Any:
            self.last_usage = TokenUsage(
                prompt_tokens=12, completion_tokens=8, total_tokens=20, calls=1
            )
            return "summary", []

    fake_lm: Any = SimpleNamespace(model="openrouter/test/m", history=[])
    base = IngestResult(
        source_type="markdown",
        source_ref="note.md",
        title="Title",
        raw_text="Some text",
    )

    # Stale usage must NOT be counted when extractor raises without replacing last_usage
    res_fail = fact_extractor.enrich_ingest_with_lm(
        base, fake_lm, extractor=_StaleFailExtractor()
    )
    assert res_fail.usage.total_tokens == 0
    assert any("boom" in w for w in res_fail.warnings)

    # Fresh usage IS counted when extractor assigns a new TokenUsage object
    res_ok = fact_extractor.enrich_ingest_with_lm(
        base, fake_lm, extractor=_FreshOkExtractor()
    )
    assert res_ok.usage.total_tokens == 20
    assert res_ok.summary == "summary"
