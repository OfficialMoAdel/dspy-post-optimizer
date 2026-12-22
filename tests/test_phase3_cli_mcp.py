"""Offline Phase 3 (Batch 3) verification tests for Headless Service, CLI, and STDIO MCP Server:
- Zero Streamlit dependency across service.py, cli.py, and mcp_server.py
- CLI end-to-end commands: workspaces, facts, validate (banned phrases + AI-slop), ingest,
  generate (stubbed optimizer + SQLite persistence), campaign (Markdown + file export),
  cascade, and export
- MCP Server JSON-RPC 2.0 protocol over STDIO (both NDJSON and Content-Length LSP framing):
  initialize, notifications/initialized, ping, tools/list, tools/call (all 8 tools),
  resources/list, resources/read, error handling (-32700, -32601, unknown tool isError=true),
  and real subprocess STDIO roundtrip test
"""

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import dspy
import pytest

from post_optimizer import cli, service, utils
from post_optimizer.core.campaign import MultiAngleCampaignGeneratorModule
from post_optimizer.core.cascade import CascadeRepurposerModule
from post_optimizer.mcp_server import (
    MCP_TOOLS,
    PostOptimizerMCPServer,
    run_stdio_server,
)
from post_optimizer.models import (
    CategoryEvaluation,
    EvaluationResult,
    PairwiseRunResult,
    TokenUsage,
)


class StubLM(dspy.BaseLM):
    def __init__(self, temperature: float = 0.7):
        super().__init__(model="openrouter/stub/model", temperature=temperature)
        self.history: List[dict] = []

    def copy(self, **kwargs: Any) -> "StubLM":
        return StubLM(temperature=kwargs.get("temperature", 0.7))

    def forward(self, prompt=None, messages=None, **kwargs):
        raise AssertionError("StubLM must stay offline")


class _StubPairwiseOptimizer:
    def run(self, initial_text: str) -> PairwiseRunResult:
        return PairwiseRunResult(
            best_content=f"Shipped cleanly: {initial_text[:60]}",
            winner_index=0,
            candidates=[{"angle": "Direct", "draft": f"Shipped cleanly: {initial_text[:60]}", "valid": "yes"}],
            evaluation=EvaluationResult(
                evaluations=[CategoryEvaluation(category="Clarity", reasoning="Crisp", score=9)],
                weights=[1.0],
            ),
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150, cost_usd=0.0005),
        )


def _isolate_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_file = tmp_path / "post_optimizer.db"
    profiles_dir = tmp_path / "compiled_profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(utils, "DB_FILE", str(db_file))
    monkeypatch.setattr(
        "post_optimizer.core.gepa_trainer.COMPILED_PROFILES_DIR", str(profiles_dir)
    )
    return db_file


# =============================================================================
# 1. Zero Streamlit Dependency in Service, CLI, and MCP Server
# =============================================================================


def test_service_cli_and_mcp_import_without_streamlit() -> None:
    script = (
        "import sys\n"
        "import post_optimizer.service\n"
        "import post_optimizer.cli\n"
        "import post_optimizer.mcp_server\n"
        "assert 'streamlit' not in sys.modules, 'streamlit leaked into CLI/MCP!'\n"
        "print('CLI_MCP_CLEAN')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "CLI_MCP_CLEAN" in proc.stdout


# =============================================================================
# 2. Headless CLI End-to-End Tests (Offline)
# =============================================================================


def test_cli_workspaces_facts_validate_ingest_and_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _isolate_db(tmp_path, monkeypatch)

    # 1. Create & list workspace
    rc = cli.main(
        [
            "workspaces",
            "create",
            "Roast Lab Cairo",
            "--platforms",
            "instagram_post,facebook_post",
            "--persona",
            "business_sales",
            "--dialect",
            "egyptian_colloquial",
            "--json",
        ]
    )
    assert rc == 0
    created_ws = json.loads(capsys.readouterr().out)
    assert created_ws["id"] == "roast_lab_cairo"

    rc = cli.main(["workspaces", "list", "--json"])
    assert rc == 0
    ws_list = json.loads(capsys.readouterr().out)
    assert ws_list["count"] == 2

    # 2. Add Fact Vault entry with banned phrases
    rc = cli.main(
        [
            "facts",
            "add",
            "--workspace",
            "roast_lab_cairo",
            "--category",
            "Pricing & Offers",
            "--content",
            "Cold brew 95 EGP every Friday.",
            "--banned",
            "إطلاق العنان, game-changer",
            "--json",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    # 3. Validate post against workspace Fact Vault (banned phrase -> exit code 1!)
    rc_bad = cli.main(
        [
            "validate",
            "--workspace",
            "roast_lab_cairo",
            "--platform",
            "instagram_post",
            "--text",
            "في عالم اليوم المتسارع نقدم تجربة game-changer للقهوة.",
            "--json",
        ]
    )
    assert rc_bad == 1
    bad_val = json.loads(capsys.readouterr().out)
    assert bad_val["is_valid"] is False
    assert "game-changer" in bad_val["banned_phrases_found"]
    assert "في عالم اليوم المتسارع" in bad_val["ai_slop_found"]

    # Clean post -> exit code 0
    rc_ok = cli.main(
        [
            "validate",
            "--workspace",
            "roast_lab_cairo",
            "--platform",
            "instagram_post",
            "--text",
            "قهوة باردة طازجة كل جمعة بـ 95 جنيه، اطلب عبر الرسائل الخاصة.",
            "--json",
        ]
    )
    assert rc_ok == 0
    ok_val = json.loads(capsys.readouterr().out)
    assert ok_val["is_valid"] is True
    assert ok_val["ai_slop_found"] == []

    # 4. Ingest local Obsidian markdown file & save facts to Vault
    note_file = tmp_path / "launch_note.md"
    note_file.write_text(
        "---\ntitle: Launch Brief\ntags: [coffee]\n---\n"
        "- Order via WhatsApp DM for 48h Cairo delivery.\n",
        encoding="utf-8",
    )
    rc_ing = cli.main(
        [
            "ingest",
            "--file",
            str(note_file),
            "--workspace",
            "roast_lab_cairo",
            "--save-vault",
            "--json",
        ]
    )
    assert rc_ing == 0
    ing_out = json.loads(capsys.readouterr().out)
    assert ing_out["source_type"] == "obsidian"
    assert ing_out["saved_to_vault_count"] >= 1

    # 5. Export entire SQLite database to JSON file
    export_file = tmp_path / "backup.json"
    rc_exp = cli.main(["export", "--out", str(export_file)])
    assert rc_exp == 0
    capsys.readouterr()
    exported = json.loads(export_file.read_text(encoding="utf-8"))
    assert len(exported["workspaces"]) == 2
    assert len(exported["fact_vault"]) >= 2


def test_cli_generate_campaign_and_cascade_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _isolate_db(tmp_path, monkeypatch)

    # Stub generate_post_payload's optimizer & LMs
    monkeypatch.setattr(service, "create_isolated_lm", lambda *a, **kw: StubLM())
    monkeypatch.setattr(service, "create_evaluator_lm", lambda *a, **kw: StubLM(0.0))

    orig_gen = service.generate_post_payload

    def _patched_gen(*args, **kwargs):
        kwargs["optimizer_override"] = _StubPairwiseOptimizer()
        return orig_gen(*args, **kwargs)

    monkeypatch.setattr(cli, "generate_post_payload", _patched_gen)

    rc = cli.main(
        [
            "generate",
            "--text",
            "One VPS with Docker Compose saves 80% on cloud bills.",
            "--platform",
            "x_single",
            "--json",
        ]
    )
    assert rc == 0
    gen_out = json.loads(capsys.readouterr().out)
    assert gen_out["run_id"] is not None
    assert gen_out["best_score"] == 9.0
    assert "Shipped cleanly" in gen_out["best_content"]

    # Stub Campaign writer -> CLI campaign --out markdown
    def _fake_campaign_writer(self, **kw):
        return dspy.Prediction(
            post_text=f"Campaign post for {kw['angle_directive'].split('.')[0]}.",
            visual_suggestion="Clean terminal chart",
        )

    monkeypatch.setattr(
        MultiAngleCampaignGeneratorModule,
        "__init__",
        lambda self, repair_attempts=1: (
            super(MultiAngleCampaignGeneratorModule, self).__init__(),
            setattr(self, "repair_attempts", repair_attempts),
            setattr(self, "last_usage", TokenUsage()),
            setattr(
                self,
                "single_writer",
                lambda **kw: _fake_campaign_writer(self, **kw),
            ),
            setattr(self, "multi_writer", lambda **kw: dspy.Prediction(parts=[])),
        )[0],
    )
    camp_md = tmp_path / "weekly.md"
    rc_camp = cli.main(
        [
            "campaign",
            "--text",
            "One VPS + Docker Compose guide",
            "--platform",
            "linkedin_post",
            "--angles",
            "educational,comparison,direct_offer",
            "--format",
            "md",
            "--out",
            str(camp_md),
        ]
    )
    assert rc_camp == 0
    capsys.readouterr()
    md_text = camp_md.read_text(encoding="utf-8")
    assert "# Weekly Multi-Angle Campaign" in md_text
    assert "Day 1 (Sun/Mon)" in md_text

    # Stub Cascade repurposer -> CLI cascade --json
    monkeypatch.setattr(
        CascadeRepurposerModule,
        "__init__",
        lambda self, repair_attempts=1: (
            super(CascadeRepurposerModule, self).__init__(),
            setattr(self, "repair_attempts", repair_attempts),
            setattr(self, "last_usage", TokenUsage()),
            setattr(
                self,
                "single_adapter",
                lambda **kw: dspy.Prediction(
                    adapted_content="Adapted native post for target platform.",
                    visual_suggestion="Clean visual card",
                ),
            ),
            setattr(self, "multi_adapter", lambda **kw: dspy.Prediction(parts=[])),
        )[0],
    )
    rc_cas = cli.main(
        [
            "cascade",
            "--source-platform",
            "x_single",
            "--targets",
            "linkedin_post,facebook_post",
            "--text",
            "One VPS + Docker Compose cuts cloud bills 80%.",
            "--json",
        ]
    )
    assert rc_cas == 0
    cas_out = json.loads(capsys.readouterr().out)
    assert len(cas_out["drafts"]) == 2
    assert all(d["error"] is None for d in cas_out["drafts"])


# =============================================================================
# 3. MCP Server JSON-RPC 2.0 Protocol Tests (NDJSON + Content-Length + Subprocess)
# =============================================================================


def test_mcp_server_ndjson_full_tool_and_resource_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_db(tmp_path, monkeypatch)

    server = PostOptimizerMCPServer(
        tool_handlers={
            "generate_post": lambda args: service.generate_post_payload(
                input_text=args["input_text"],
                platform_id=args.get("platform_id", "x_single"),
                workspace_id=args.get("workspace_id", "default"),
                generator_lm=StubLM(),
                evaluator_lm=StubLM(0.0),
                optimizer_override=_StubPairwiseOptimizer(),
            ),
        }
    )

    requests_list: List[Dict[str, Any]] = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},  # notification -> NO response
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "add_fact",
                "arguments": {
                    "category": "Pricing & Offers",
                    "content": "Starter plan is $15/mo.",
                    "banned_phrases": ["delve", "إطلاق العنان"],
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "validate_post",
                "arguments": {
                    "platform_id": "x_single",
                    "content": "Let us delve into our starter plan!",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "ingest_content",
                "arguments": {
                    "markdown_text": "---\ntitle: Obsidian Note\n---\n- Pro tier $29/mo with [[Fast Sync]].",
                    "filename": "obsidian_note.md",
                    "save_to_vault": True,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "generate_post",
                "arguments": {
                    "input_text": "SQLite WAL handles high throughput locally.",
                    "platform_id": "x_single",
                },
            },
        },
        {"jsonrpc": "2.0", "id": 8, "method": "resources/list"},
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "resources/read",
            "params": {"uri": "post-optimizer://workspace/default/fact-vault"},
        },
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        },
        {"jsonrpc": "2.0", "id": 11, "method": "unknown/method"},
    ]

    in_buf = io.BytesIO(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in requests_list).encode("utf-8") + b"\n"
    )
    out_buf = io.BytesIO()
    run_stdio_server(server=server, in_stream=in_buf, out_stream=out_buf)

    lines = [ln for ln in out_buf.getvalue().decode("utf-8").splitlines() if ln.strip()]
    # 12 messages sent, 1 notification -> 11 responses expected
    assert len(lines) == 11
    resps = {json.loads(ln)["id"]: json.loads(ln) for ln in lines}

    assert resps[1]["result"]["serverInfo"]["name"] == "post-optimizer"
    assert resps[2]["result"] == {}
    tool_names = [t["name"] for t in resps[3]["result"]["tools"]]
    assert len(tool_names) == len(MCP_TOOLS)
    assert len(tool_names) >= 8
    assert {"list_workspaces", "validate_post", "ingest_content", "generate_post", "generate_campaign", "cascade_repurpose"}.issubset(set(tool_names))

    assert resps[4]["result"]["isError"] is False
    val_struct = resps[5]["result"]["structuredContent"]
    assert val_struct["is_valid"] is False
    assert "delve" in val_struct["banned_phrases_found"]

    ing_struct = resps[6]["result"]["structuredContent"]
    assert ing_struct["source_type"] == "obsidian"
    assert ing_struct["saved_to_vault_count"] >= 1

    gen_struct = resps[7]["result"]["structuredContent"]
    assert gen_struct["run_id"] is not None
    assert "Shipped cleanly" in gen_struct["best_content"]

    res_uris = [r["uri"] for r in resps[8]["result"]["resources"]]
    assert "post-optimizer://workspaces" in res_uris
    assert "post-optimizer://workspace/default/fact-vault" in res_uris

    vault_json = json.loads(resps[9]["result"]["contents"][0]["text"])
    assert vault_json["facts_count"] >= 2

    # Unknown tool returns structured isError=True; unknown method returns -32601
    assert resps[10]["result"]["isError"] is True
    assert resps[11]["error"]["code"] == -32601


def test_mcp_server_content_length_lsp_framing_and_invalid_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_db(tmp_path, monkeypatch)

    msg = json.dumps({"jsonrpc": "2.0", "id": 42, "method": "ping"}).encode("utf-8")
    framed = f"Content-Length: {len(msg)}\r\n\r\n".encode("ascii") + msg
    bad_ndjson = b"{not valid json\n"

    in_buf = io.BytesIO(framed + bad_ndjson)
    out_buf = io.BytesIO()
    run_stdio_server(server=PostOptimizerMCPServer(), in_stream=in_buf, out_stream=out_buf)

    raw_out = out_buf.getvalue()
    assert raw_out.startswith(b"Content-Length: ")
    header_part, rest = raw_out.split(b"\r\n\r\n", 1)
    expected_len = int(header_part.split(b":", 1)[1].strip())
    first_resp = json.loads(rest[:expected_len].decode("utf-8"))
    assert first_resp == {"jsonrpc": "2.0", "id": 42, "result": {}}

    # Second response (NDJSON parse error -32700)
    second_resp = json.loads(rest[expected_len:].decode("utf-8").strip())
    assert second_resp["error"]["code"] == -32700


def test_mcp_server_live_subprocess_stdio_roundtrip() -> None:
    """Spawn `python -m post_optimizer.mcp_server` as a real STDIO subprocess and verify handshake + tools/list."""
    init_req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    list_req = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    stdin_payload = f"{init_req}\n{list_req}\n"

    proc = subprocess.run(
        [sys.executable, "-m", "post_optimizer.mcp_server"],
        input=stdin_payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(out_lines) == 2
    r1 = json.loads(out_lines[0])
    r2 = json.loads(out_lines[1])
    assert r1["id"] == 1 and r1["result"]["serverInfo"]["name"] == "post-optimizer"
    assert r2["id"] == 2 and len(r2["result"]["tools"]) == len(MCP_TOOLS)
