"""Regression tests for Report 1 Wave 3 (Performance & SQLite) and Wave 4 (Typing, SSOT & Cleanup)."""

import argparse
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

from post_optimizer import services
from post_optimizer.config.container import build_container
from post_optimizer.constants import DEFAULT_WORKSPACE_ID, VOICE_STRATEGIES
from post_optimizer.controllers.cli.commands.content import cmd_campaign
from post_optimizer.controllers.cli.parser import build_parser
from post_optimizer.controllers.mcp import schemas as mcp_schemas
from post_optimizer.core import drift_gate, register_packs
from post_optimizer.lm_factory import fingerprint_api_key
from post_optimizer.models import RouteRecommendation, TokenUsage
from post_optimizer.platforms import (
    PLATFORM_ALIASES,
    PLATFORM_PROFILES,
    get_persona_preset,
)
from post_optimizer.repositories.errors import StorageError
from post_optimizer.repositories.protocols import UNSET, UnsetType
from post_optimizer.repositories.sqlite.connection import (
    SqliteConnectionManager,
    reset_initialized_db_cache,
)
from post_optimizer.services import diagnostics, routing, voice
from post_optimizer.shared import html_renderers

# =============================================================================
# Wave 3: Performance & SQLite Lock Contention
# =============================================================================


def test_w3_compile_arabic_tolerant_pattern_is_memoized() -> None:
    drift_gate.compile_arabic_tolerant_pattern.cache_clear()
    p1 = drift_gate.compile_arabic_tolerant_pattern("ليس مجرد .* بل هو")
    p2 = drift_gate.compile_arabic_tolerant_pattern("ليس مجرد .* بل هو")
    p3 = drift_gate._compile_arabic_tolerant_pattern("ليس مجرد .* بل هو")
    assert p1 is p2
    assert p1 is p3
    assert drift_gate.compile_arabic_tolerant_pattern.cache_info().hits >= 2


def test_w3_combined_phrase_regex_memoized_in_html_renderers() -> None:
    html_renderers._combined_phrase_regex.cache_clear()
    html1, matched1 = html_renderers.render_ai_slop_highlighted_html(
        "This is a game-changer for teams.",
        extra_phrases=["custom-ban"],
    )
    html2, matched2 = html_renderers.render_ai_slop_highlighted_html(
        "Another game-changer post.",
        extra_phrases=["custom-ban"],
    )
    assert "slop-mark" in html1 and "slop-mark" in html2
    assert matched1 and matched2
    assert html_renderers._combined_phrase_regex.cache_info().hits >= 1


def test_w3_recommend_content_route_skips_container_and_tolerates_missing_last_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not hasattr(routing, "resolve_adapter_for_route")
    assert "resolve_adapter_for_route" not in services.__all__

    def _forbid_container() -> Any:
        raise AssertionError("build_default_container must not be called for adapter_key only")

    monkeypatch.setattr(
        "post_optimizer.config.container.build_default_container", _forbid_container
    )

    class _StubLM:
        model = "openrouter/test/m"

        def __init__(self) -> None:
            self.history: List[Dict[str, Any]] = []

    class _DuckRouter:
        # Intentionally omits `last_usage` attribute
        def __call__(self, **kwargs: Any) -> RouteRecommendation:
            return RouteRecommendation(
                recommended_anchor="linkedin_post",
                recommended_cascade=["x_single"],
                suggested_parts=5,
                reasoning="Long-form engineering story fits LinkedIn best.",
            )

    usage_out: List[TokenUsage] = []
    rec = routing.recommend_content_route(
        input_text="VPS Docker Compose migration breakdown",
        active_platform_ids=["linkedin_post", "x_single"],
        persona=get_persona_preset("tech_practitioner"),
        router_lm=_StubLM(),
        adapter_key="xml",
        usage_out=usage_out,
        router_module=_DuckRouter(),  # type: ignore[arg-type]
        container=None,
    )
    assert rec.recommended_anchor == "linkedin_post"
    assert len(usage_out) == 1


def test_w3_sqlite_transaction_preserves_non_sqlite_errors_and_rolls_back(
    tmp_path: Path,
) -> None:
    c = build_container(db_path=str(tmp_path / "tx_err.db"), data_dir=tmp_path)

    with pytest.raises(ValueError, match="caller domain error"):
        with c.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO fact_vault (workspace_id, category, content, banned_phrases_json, updated_at)
                VALUES (?, ?, ?, '[]', '2026-12-29 00:00:00')
                """,
                (DEFAULT_WORKSPACE_ID, "Product & Features", "Should be rolled back"),
            )
            raise ValueError("caller domain error")

    assert c.knowledge.list_facts(DEFAULT_WORKSPACE_ID) == []

    # Raw sqlite3 errors are still wrapped in StorageError
    with pytest.raises(StorageError, match="SQLite transaction failed"):
        with c.db.transaction() as conn:
            conn.execute("SELECT * FROM definitely_missing_table_w3")


def test_w3_sqlite_init_schema_fast_path_avoids_wal_write_lock_on_steady_state(
    tmp_path: Path,
) -> None:
    assert not hasattr(SqliteConnectionManager, "_ensure_initialized_once")

    db_path = tmp_path / "steady_state.db"
    c = build_container(db_path=str(db_path), data_dir=tmp_path)
    assert c.db.get_journal_mode() == "wal"

    # Simulate WAL checkpoint changing ctime_ns (invalidating INITIALIZED_DB_SIGS)
    reset_initialized_db_cache(str(db_path))

    wal_write_connects = 0
    mgr = SqliteConnectionManager(str(db_path), ensure_schema=False)
    orig_default_connect = mgr.default_connect

    def _spy_connect(set_wal: bool) -> sqlite3.Connection:
        nonlocal wal_write_connects
        if set_wal:
            wal_write_connects += 1
        return orig_default_connect(set_wal=set_wal)

    mgr._connect_hook = _spy_connect
    mgr.ensure_initialized()
    assert wal_write_connects == 0


# =============================================================================
# Wave 4: Typing, SSOT, Config & Cleanup
# =============================================================================


def test_w4_platform_aliases_ssot_and_dead_alias_removed(tmp_path: Path) -> None:
    assert PLATFORM_ALIASES == {"single": "x_single", "thread": "x_thread"}
    for target in PLATFORM_ALIASES.values():
        assert target in PLATFORM_PROFILES

    assert not hasattr(register_packs, "_prompt_warmth_label")

    c = build_container(db_path=str(tmp_path / "voice_alias.db"), data_dir=tmp_path)
    with pytest.raises(ValueError) as exc_info:
        voice.delete_compiled_voice_profile("bogus_plat", DEFAULT_WORKSPACE_ID, container=c)
    assert "single" in str(exc_info.value)
    assert "x_single" in str(exc_info.value)


def test_w4_mcp_and_cli_voice_strategies_and_parser_validation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected_strategies = list(VOICE_STRATEGIES.values())
    assert mcp_schemas._VOICE_STRATEGY_ENUM == expected_strategies

    parser = build_parser()
    # Deduplicates CSV lists across --targets and --angles
    parsed_cas = parser.parse_args(
        [
            "cascade",
            "--source-platform",
            "linkedin_post",
            "--targets",
            "x_single,instagram_post,x_single",
            "--text",
            "Anchor post",
        ]
    )
    assert parsed_cas.targets == "x_single,instagram_post"

    parsed_camp = parser.parse_args(
        [
            "campaign",
            "--text",
            "Brief",
            "--angles",
            "educational,comparison,educational",
        ]
    )
    assert parsed_camp.angles == "educational,comparison"

    # Rejects unknown handler keys dynamically via sub.choices
    with pytest.raises(ValueError, match="Unknown CLI handler\\(s\\): typo_cmd"):
        build_parser(handlers={"typo_cmd": lambda _args: 0})

    # cmd_campaign emits helpful stderr note when < 3 unique angles provided
    args = argparse.Namespace(
        text="Brief text",
        file=None,
        url=None,
        platform="linkedin_post",
        workspace=DEFAULT_WORKSPACE_ID,
        angles="educational",
        persona=None,
        language=None,
        dialect=None,
        pack=None,
        warmth=None,
        voice_strategy=None,
        parts=5,
        model=None,
        adapter=None,
        format="json",
        out=None,
        show_examples=False,
        debug_prompt=False,
    )
    rc = cmd_campaign(
        args,
        campaign_fn=lambda **kw: {"posts": [], "markdown": "# ok"},
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "will pad to 3 angles" in captured.err


def test_w4_paths_expanduser_typed_unset_and_diagnostics_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. UNSET is typed via dedicated public UnsetType singleton sentinel
    assert isinstance(UNSET, UnsetType)
    assert UnsetType() is UNSET
    assert repr(UNSET) == "UNSET"

    # 2. ENV_FILE / DATA_DIR call .expanduser()
    env = dict(os.environ)
    env["POST_OPTIMIZER_DATA_DIR"] = "~/po_test_data"
    env["POST_OPTIMIZER_ENV_FILE"] = "~/po_test.env"
    code = (
        "import post_optimizer.config.paths as p\n"
        "print(str(p.DATA_DIR))\n"
        "print(str(p.ENV_FILE))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out_lines = proc.stdout.strip().splitlines()
    assert not out_lines[0].startswith("~")
    assert not out_lines[1].startswith("~")
    assert Path(out_lines[0]) == Path("~/po_test_data").expanduser()
    assert Path(out_lines[1]) == Path("~/po_test.env").expanduser()

    # 3. Shared fingerprint_api_key + container failure handled without assert
    assert fingerprint_api_key("") == "missing"
    expected_fp = fingerprint_api_key("sk-or-v1-test-key")
    assert len(expected_fp) == 12

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-key")
    monkeypatch.setattr(
        diagnostics,
        "resolve_container",
        lambda container=None: (_ for _ in ()).throw(RuntimeError("DB locked")),
    )
    report = diagnostics.run_doctor(check_network=True, live_check=False)
    assert report.checks["api_key"]["fingerprint"] == expected_fp
    assert report.checks["database"]["ok"] is False
    assert "DB locked" in report.checks["database"]["error"]
    assert report.checks["register_packs"]["ok"] is False
    assert report.checks["network"]["ok"] is False
