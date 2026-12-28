"""Regression tests for Phase R3 (P2): GitHub client, MCP JSON-RPC/schemas, and CLI parser hardening."""

import json
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from post_optimizer import cli
from post_optimizer.clients.github_client import fetch_github_repo
from post_optimizer.constants import (
    DEFAULT_CAMPAIGN_ANGLE_IDS,
    FACT_VAULT_CATEGORIES,
    GLOSSARY_KINDS,
)
from post_optimizer.controllers.cli.parser import build_parser
from post_optimizer.controllers.mcp.schemas import MCP_PROTOCOL_VERSION, MCP_TOOLS
from post_optimizer.controllers.mcp.server import PostOptimizerMCPServer


def test_r3_github_client_non_dict_meta_and_bad_base64_readme() -> None:
    def _public_dns(host: str, port: int) -> List[Any]:
        return [(2, 1, 6, "", ("93.184.216.34", port))]

    def _stub_get(url: str, **kwargs: Any) -> Any:
        if url.endswith("/readme"):
            # Valid JSON envelope with malformed base64 content
            return SimpleNamespace(
                status_code=200,
                headers={},
                content=json.dumps({"content": "!!!not-base64!!!"}).encode("utf-8"),
            )
        # Valid JSON, but list instead of dict
        return SimpleNamespace(
            status_code=200,
            headers={},
            content=b'["not", "a", "dict"]',
        )

    res = fetch_github_repo(
        "https://github.com/acme/demo-repo",
        http_get=_stub_get,
        resolver=_public_dns,
    )
    assert isinstance(res["repo_meta"], dict) and res["repo_meta"] == {}
    assert res["readme_text"] == ""
    assert any("Unexpected GitHub repository metadata" in w for w in res["warnings"])
    assert any("Could not decode GitHub README" in w for w in res["warnings"])


def test_r3_mcp_server_protocol_validation_and_error_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    srv = PostOptimizerMCPServer()

    # 1. Missing or non-string method returns -32600 Invalid Request (not -32601)
    for bad_req in (
        {"jsonrpc": "2.0", "id": 1},
        {"jsonrpc": "2.0", "id": 2, "method": 123},
        {"jsonrpc": "2.0", "id": 3, "method": "   "},
    ):
        resp = srv.handle_request(bad_req)
        assert resp is not None
        assert resp["error"]["code"] == -32600

    # 2. Unsupported protocolVersion falls back to MCP_PROTOCOL_VERSION
    init_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "initialize",
            "params": {"protocolVersion": "2099-01-01"},
        }
    )
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION

    # 3. Falsy non-dict `arguments` (e.g. [], "", 0) returns tool error instead of coercing to {}
    for bad_args in ([], "", 0):
        call_resp = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "list_workspaces", "arguments": bad_args},
            }
        )
        assert call_resp is not None
        assert call_resp["result"]["isError"] is True
        assert "must be an object" in call_resp["result"]["content"][0]["text"]

    # 4. cascade_repurpose rejects string / empty target_platform_ids
    for bad_targets in ("linkedin_post", [], None):
        casc_resp = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "cascade_repurpose",
                    "arguments": {
                        "anchor_content": "Anchor",
                        "source_platform_id": "x_single",
                        "target_platform_ids": bad_targets,
                    },
                },
            }
        )
        assert casc_resp is not None
        assert casc_resp["result"]["isError"] is True
        assert "non-empty list" in casc_resp["result"]["content"][0]["text"]

    # 5. resources/list catches DB/service exceptions cleanly (-32603) instead of crashing server
    monkeypatch.setattr(
        "post_optimizer.controllers.mcp.server.list_workspaces_payload",
        lambda: (_ for _ in ()).throw(RuntimeError("SQLite unavailable")),
    )
    res_list = srv.handle_request({"jsonrpc": "2.0", "id": 7, "method": "resources/list"})
    assert res_list is not None
    assert res_list["error"]["code"] == -32603
    assert "SQLite unavailable" in res_list["error"]["message"]

    # 6. voice_strategy forwarded to generate_campaign & cascade_repurpose
    captured_campaign: Dict[str, Any] = {}
    captured_cascade: Dict[str, Any] = {}
    monkeypatch.setattr(
        "post_optimizer.controllers.mcp.server.generate_campaign_payload",
        lambda **kw: captured_campaign.update(kw) or {"ok": True},
    )
    monkeypatch.setattr(
        "post_optimizer.controllers.mcp.server.cascade_repurpose_payload",
        lambda **kw: captured_cascade.update(kw) or {"ok": True},
    )
    srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "generate_campaign",
                "arguments": {"source_brief": "Launch", "voice_strategy": "hybrid"},
            },
        }
    )
    srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "cascade_repurpose",
                "arguments": {
                    "anchor_content": "Anchor",
                    "source_platform_id": "x_single",
                    "target_platform_ids": ["linkedin_post"],
                    "voice_strategy": "gepa",
                },
            },
        }
    )
    assert captured_campaign["voice_strategy"] == "hybrid"
    assert captured_cascade["voice_strategy"] == "gepa"


def test_r3_mcp_schemas_immutable_enums_voice_strategy_and_dynamic_default() -> None:
    tools_by_name = {t["name"]: t["inputSchema"] for t in MCP_TOOLS}

    # generate_post does not hardcode "default": "x_single"
    gen_plat = tools_by_name["generate_post"]["properties"]["platform_id"]
    assert "default" not in gen_plat

    # generate_campaign and cascade_repurpose expose voice_strategy
    assert "voice_strategy" in tools_by_name["generate_campaign"]["properties"]
    assert "voice_strategy" in tools_by_name["cascade_repurpose"]["properties"]

    # Schema enum lists are copies, not references to shared module constants
    assert (
        tools_by_name["add_fact"]["properties"]["category"]["enum"]
        is not FACT_VAULT_CATEGORIES
    )
    assert (
        tools_by_name["generate_campaign"]["properties"]["angle_ids"]["items"]["enum"]
        is not DEFAULT_CAMPAIGN_ANGLE_IDS
    )
    assert (
        tools_by_name["add_glossary_entry"]["properties"]["kind"]["enum"]
        is not GLOSSARY_KINDS
    )


def test_r3_cli_parser_validation_and_cascade_voice_strategy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Unknown handler key raises ValueError fast
    with pytest.raises(ValueError, match="Unknown CLI handler"):
        build_parser(handlers={"generat": lambda a: 0})

    parser = build_parser()

    # 2. --parts enforces 2..10 bounds on generate, campaign, cascade
    for cmd in (
        ["generate", "--text", "hi", "--parts", "0"],
        ["generate", "--text", "hi", "--parts", "50"],
        ["campaign", "--text", "hi", "--parts", "1"],
        ["cascade", "--source-platform", "x_single", "--targets", "linkedin_post", "--text", "hi", "--parts", "11"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(cmd)

    # 3. --platforms, --targets, and --angles fail fast on typos
    with pytest.raises(SystemExit):
        parser.parse_args(["workspaces", "create", "Demo", "--platforms", "linkedin,x"])
    with pytest.raises(SystemExit):
        parser.parse_args(["campaign", "--text", "brief", "--angles", "foo,bar"])
    with pytest.raises(SystemExit):
        parser.parse_args(["cascade", "--source-platform", "x_single", "--targets", "bogus", "--text", "hi"])

    # 4. Mutually exclusive --text / --file
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "--text", "hi", "--file", "a.md"])
    with pytest.raises(SystemExit):
        parser.parse_args(["validate", "--text", "hi", "--file", "a.md"])
    with pytest.raises(SystemExit):
        parser.parse_args(["packs", "extract", "--name", "My", "--text", "a", "--file", "a.md"])

    # 5. cascade accepts --voice-strategy and forwards it to cascade_repurpose_payload
    captured: Dict[str, Any] = {}
    monkeypatch.setattr(
        cli,
        "cascade_repurpose_payload",
        lambda **kw: captured.update(kw) or {"drafts": []},
    )
    rc = cli.main(
        [
            "cascade",
            "--source-platform",
            "x_single",
            "--targets",
            "linkedin_post",
            "--text",
            "Approved anchor post",
            "--voice-strategy",
            "hybrid",
            "--json",
        ]
    )
    assert rc == 0
    assert captured["voice_strategy"] == "hybrid"
