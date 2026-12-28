"""Regression tests for Phase R1 (P0) fixes: UI switcher, env concurrency, SQLite contracts, MCP framing, and HTTP/Ingest security."""

import http.server
import io
import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List

import pytest
import requests

from post_optimizer import db as db_mod
from post_optimizer import utils
from post_optimizer.config.container import build_container
from post_optimizer.config.env import ensure_env_loaded, reset_loaded_env_cache
from post_optimizer.constants import DEFAULT_ACTIVE_PLATFORMS, DEFAULT_WORKSPACE_ID
from post_optimizer.core.ingest import IngestError
from post_optimizer.models import VoiceProfileRecord, Workspace
from post_optimizer.repositories.errors import StorageError
from post_optimizer.repositories.sqlite.connection import (
    INITIALIZED_DB_SIGS,
    reset_initialized_db_cache,
)
from post_optimizer.repositories.voice_artifact_store import write_json_dict
from post_optimizer.services.ingest_service import ALLOWED_INGEST_ROOTS_ENV, ingest_source
from post_optimizer.transport.http_client import (
    HttpTransportError,
    _PinnedIPHTTPAdapter,
    safe_http_get,
    validate_public_url,
)
from post_optimizer.transport.mcp_stdio import (
    McpFramingError,
    StdioTransport,
    read_mcp_message,
)

APP_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py"
)


# ---------------------------------------------------------------------------
# R1.1: Programmatic Workspace Switcher Synchronization (AppTest)
# ---------------------------------------------------------------------------


def test_r1_1_workspace_create_and_delete_switch_cleanly_in_sidebar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    def _mock_catalog(free_only: bool = False) -> Dict[str, str]:
        return {"Claude Sonnet 4.5": "openrouter/anthropic/claude-sonnet-4.5"}

    db_file = tmp_path / "r1_1_ws_switch.db"
    profiles_dir = tmp_path / "profiles"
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

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    assert at.session_state["active_workspace_id"] == DEFAULT_WORKSPACE_ID

    # Create a new workspace via the sidebar expander -> must stay active after rerun
    name_in = next(
        ti for ti in at.sidebar.text_input if ti.key == "new_workspace_name_input"
    )
    name_in.set_value("Alpha Brand").run()
    create_btn = next(
        b for b in at.sidebar.button if b.key == "create_workspace_btn"
    )
    create_btn.click().run()
    assert not at.exception
    assert at.session_state["active_workspace_id"] == "alpha_brand"
    ws_select = next(
        sb for sb in at.sidebar.selectbox if sb.key == "workspace_switcher_select"
    )
    assert ws_select.value == "alpha_brand"

    # Delete button must be disabled until workspace-scoped confirmation checkbox is checked (#172)
    del_btn_before = next(
        b for b in at.sidebar.button if b.key == "delete_active_workspace_btn"
    )
    assert del_btn_before.disabled is True
    confirm_cb = next(
        cb for cb in at.sidebar.checkbox if cb.key == "confirm_delete_ws_alpha_brand"
    )
    confirm_cb.check().run()
    assert not at.exception

    # Delete the active custom workspace -> must switch cleanly to default without KeyError
    del_btn = next(
        b for b in at.sidebar.button if b.key == "delete_active_workspace_btn"
    )
    assert del_btn.disabled is False
    del_btn.click().run()
    assert not at.exception
    assert at.session_state["active_workspace_id"] == DEFAULT_WORKSPACE_ID
    ws_select_after = next(
        sb for sb in at.sidebar.selectbox if sb.key == "workspace_switcher_select"
    )
    assert ws_select_after.value == DEFAULT_WORKSPACE_ID


# ---------------------------------------------------------------------------
# R1.3: Thread-Safe `.env` Loading
# ---------------------------------------------------------------------------


def test_r1_3_ensure_env_loaded_thread_safe_and_does_not_pin_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_API_KEY=sk-from-dotenv-file\nR1_3_TEST_NON_SECRET=ok\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("R1_3_TEST_NON_SECRET", raising=False)
    reset_loaded_env_cache()

    barrier = threading.Barrier(6)
    errors: List[Exception] = []

    def _worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5)
            ensure_env_loaded(str(env_file) if idx % 2 == 0 else env_file)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert not errors
    assert os.environ.get("R1_3_TEST_NON_SECRET") == "ok"
    assert "OPENROUTER_API_KEY" not in os.environ
    reset_loaded_env_cache()


# ---------------------------------------------------------------------------
# R1.4: SQLite Persistence & Artifact Store Contract Regressions
# ---------------------------------------------------------------------------


def test_r1_4_sqlite_contracts_wrapping_pragmas_indexes_and_corrupt_export(
    tmp_path: Path,
) -> None:
    legacy_drop_db = tmp_path / "r1_4_legacy.db"
    reset_initialized_db_cache(str(legacy_drop_db))

    c_leg = sqlite3.connect(str(legacy_drop_db))
    c_leg.execute("CREATE TABLE fact_vault (id INTEGER PRIMARY KEY, workspace_id TEXT)")
    c_leg.execute("CREATE INDEX idx_fact_vault_workspace ON fact_vault(workspace_id)")
    c_leg.commit()
    c_leg.close()

    db = db_mod.Database(db_path=str(legacy_drop_db))
    with db.transaction() as conn:
        # Legacy index dropped, new index present
        idx_names = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert "idx_fact_vault_workspace" not in idx_names
        assert "idx_fact_vault_ws" in idx_names
        # PRAGMA synchronous = NORMAL (1) on normal transaction connections (set_wal=False)
        sync_val = conn.execute("PRAGMA synchronous").fetchone()[0]
        assert int(sync_val) == 1

    # Direct init_schema() updates INITIALIZED_DB_SIGS memoization cache
    reset_initialized_db_cache(str(legacy_drop_db))
    db.init_schema()
    assert str(legacy_drop_db.resolve()) in INITIALIZED_DB_SIGS

    # transaction() wraps raw sqlite3 errors into StorageError
    with pytest.raises(StorageError, match="SQLite transaction failed"):
        with db.transaction() as conn:
            conn.execute("SELECT * FROM nonexistent_table_r1_4")

    # upsert_workspace normalizes empty active_platforms & trims default_register_pack
    ws = db.upsert_workspace(
        Workspace(
            id="norm_ws",
            name="Normalized",
            active_platforms=[],
            default_register_pack="  egyptian_tech_builder  ",
        )
    )
    assert ws.active_platforms == list(DEFAULT_ACTIVE_PLATFORMS)
    assert ws.default_register_pack == "egyptian_tech_builder"
    reloaded = db.get_workspace("norm_ws")
    assert reloaded is not None
    assert reloaded.active_platforms == list(DEFAULT_ACTIVE_PLATFORMS)
    assert reloaded.default_register_pack == "egyptian_tech_builder"

    # delete_workspace("default") raises StorageError
    with pytest.raises(StorageError, match="Cannot delete the default workspace"):
        db.delete_workspace(DEFAULT_WORKSPACE_ID)

    # container.voice_profiles ensures default workspace even when called directly
    container = build_container(db_path=str(tmp_path / "r1_4_voice.db"))
    saved_vp = container.voice_profiles.upsert_voice_profile(
        VoiceProfileRecord(
            workspace_id=DEFAULT_WORKSPACE_ID,
            platform_id="x_single",
            dialect="professional_modern",
            strategy="gepa",
            artifact_path="x_single_voice.json",
            trained_on_count=3,
        )
    )
    assert saved_vp.id is not None

    # export_all_to_dict survives malformed JSON cells without aborting
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
            ("corrupt_key", "{not-valid-json", "2026-12-29 00:00:00"),
        )
        conn.execute(
            "INSERT INTO platform_rubrics (workspace_id, platform_id, categories_json) VALUES (?, ?, ?)",
            ("norm_ws", "x_single", "[broken"),
        )
    exported = db.export_all_to_dict()
    assert "corrupt_key" not in exported["settings"]
    corrupt_rubrics = [
        r for r in exported["platform_rubrics"] if r["workspace_id"] == "norm_ws"
    ]
    assert corrupt_rubrics and corrupt_rubrics[0]["categories"] == []


def test_r1_4_voice_artifact_write_json_dict_is_atomic(tmp_path: Path) -> None:
    target = tmp_path / "x_single_voice.json"
    write_json_dict(str(target), {"version": 1, "ok": True})
    assert json.loads(target.read_text(encoding="utf-8"))["version"] == 1

    # Unserializable payload must raise StorageError and preserve prior valid artifact intact
    with pytest.raises(StorageError):
        write_json_dict(str(target), {"bad": object()})
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1, "ok": True}


# ---------------------------------------------------------------------------
# R1.5: Ingest Extension/Root Guard, MCP Framing & HTTP Client Hardening
# ---------------------------------------------------------------------------


def test_r1_5_ingest_file_path_extension_and_optional_root_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "r1_5_ingest.db"
    monkeypatch.setattr(utils, "DB_FILE", str(db_file))

    secret_file = tmp_path / "secrets.env"
    secret_file.write_text("OPENROUTER_API_KEY=sk-nope\n", encoding="utf-8")
    with pytest.raises(IngestError, match="Unsupported file type"):
        ingest_source(file_path=str(secret_file))

    # Allowed extension works when no root restriction is configured
    allowed_dir = tmp_path / "vault"
    outside_dir = tmp_path / "outside"
    allowed_dir.mkdir()
    outside_dir.mkdir()
    note_in = allowed_dir / "post.md"
    note_out = outside_dir / "post.md"
    note_in.write_text("# Valid Note\n\nDocker Compose saves 75% cost.", encoding="utf-8")
    note_out.write_text("# Outside Note\n\nSome content here.", encoding="utf-8")

    res_unrestricted, _, _ = ingest_source(file_path=str(note_out))
    assert "Outside Note" in res_unrestricted.title or "Some content" in res_unrestricted.raw_text

    # Opt-in root allowlist blocks outside files while allowing vault files
    monkeypatch.setenv(ALLOWED_INGEST_ROOTS_ENV, str(allowed_dir))
    res_allowed, _, _ = ingest_source(file_path=str(note_in))
    assert "Docker Compose" in res_allowed.raw_text
    with pytest.raises(IngestError, match="outside allowed ingest roots"):
        ingest_source(file_path=str(note_out))


def test_r1_5_mcp_stdio_framing_bounds_and_recovery() -> None:
    # 1a. Slightly oversized complete NDJSON line emits NDJSON -32700 and recovers for next line
    slightly_over = (b'{"a":"' + b"x" * 57 + b'"}\n') + b'{"jsonrpc":"2.0","id":9,"method":"ping"}\n'
    out = io.BytesIO()
    transport = StdioTransport(
        in_stream=io.BytesIO(slightly_over),
        out_stream=out,
        max_bytes=64,
    )
    transport.serve(lambda msg: {"jsonrpc": "2.0", "id": msg.get("id"), "result": {}})
    lines = [ln for ln in out.getvalue().decode("utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert not lines[0].startswith("Content-Length:")
    assert json.loads(lines[0])["error"]["code"] == -32700
    assert json.loads(lines[1])["id"] == 9

    # 1b. Huge NDJSON line stops at bounded read (no OOM), emits ONE NDJSON -32700, and exits cleanly
    huge_ndjson = (b'{"a":"' + b"x" * 200 + b'"}\n') + b'{"jsonrpc":"2.0","id":10,"method":"ping"}\n'
    out_huge = io.BytesIO()
    StdioTransport(
        in_stream=io.BytesIO(huge_ndjson),
        out_stream=out_huge,
        max_bytes=64,
    ).serve(lambda msg: {"jsonrpc": "2.0", "id": msg.get("id"), "result": {}})
    huge_lines = [ln for ln in out_huge.getvalue().decode("utf-8").splitlines() if ln.strip()]
    assert len(huge_lines) == 1
    assert not huge_lines[0].startswith("Content-Length:")
    assert json.loads(huge_lines[0])["error"]["code"] == -32700

    # 2. Out-of-bounds Content-Length emits ONE LSP -32700 and aborts loop (no cascade on unread body)
    bad_lsp = (
        b"Content-Length: 999999\r\n\r\n"
        b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
        b'{"jsonrpc":"2.0","id":2,"method":"ping"}\n'
    )
    out2 = io.BytesIO()
    transport2 = StdioTransport(
        in_stream=io.BytesIO(bad_lsp),
        out_stream=out2,
        max_bytes=64,
    )
    transport2.serve(lambda msg: {"jsonrpc": "2.0", "id": msg.get("id"), "result": {}})
    raw_out2 = out2.getvalue()
    assert raw_out2.startswith(b"Content-Length:")
    assert raw_out2.count(b"-32700") == 1
    assert b'"id": 1' not in raw_out2

    # 3. Unterminated oversized NDJSON line raises non-recoverable McpFramingError
    with pytest.raises(McpFramingError) as exc_info:
        read_mcp_message(io.BytesIO(b"{" + b"z" * 200), max_bytes=64)
    assert exc_info.value.framing == "ndjson"
    assert exc_info.value.recoverable is False


def test_r1_5_http_client_port_3xx_redirect_headers_body_error_and_pinned_ip() -> None:
    def _public_dns(host: str, port: int) -> List[Any]:
        return [(2, 1, 6, "", ("93.184.216.34", port))]

    # 1. Invalid port / malformed URL raises HttpTransportError (not raw ValueError)
    with pytest.raises(HttpTransportError, match="Invalid port"):
        validate_public_url("https://host.unit.invalid:99999/path", resolver=_public_dns)
    with pytest.raises(HttpTransportError, match="Malformed URL"):
        validate_public_url("https://[::1/bad", resolver=_public_dns)

    # 2. 3xx without Location must NOT close response before body read
    class _NoLocResp:
        def __init__(self) -> None:
            self.status_code = 302
            self.headers: Dict[str, str] = {}
            self.closed = False

        def iter_content(self, chunk_size: int = 65536):
            if self.closed:
                raise RuntimeError("Response was closed before reading body!")
            yield b"redirect-body"

        def close(self) -> None:
            self.closed = True

    status, body, _ = safe_http_get(
        "https://site.unit.invalid/noloc",
        http_get=lambda u, **kw: _NoLocResp(),
        resolver=_public_dns,
    )
    assert status == 302
    assert body == "redirect-body"

    # 3. Cross-origin redirect strips Authorization & Cookie headers
    seen_headers: List[Dict[str, str]] = []

    class _SimpleResp:
        def __init__(self, status_code: int, headers: Dict[str, str], payload: bytes) -> None:
            self.status_code = status_code
            self.headers = headers
            self._payload = payload

        def iter_content(self, chunk_size: int = 65536):
            yield self._payload

        def close(self) -> None:
            pass

    def _xorigin_get(url: str, **kwargs: Any) -> _SimpleResp:
        seen_headers.append(dict(kwargs.get("headers") or {}))
        if "origin-a.unit.invalid" in url:
            return _SimpleResp(302, {"Location": "https://origin-b.unit.invalid/final"}, b"")
        return _SimpleResp(200, {}, b"ok")

    safe_http_get(
        "https://origin-a.unit.invalid/start",
        headers={"Authorization": "Bearer secret", "Cookie": "sid=1", "X-Custom": "keep"},
        http_get=_xorigin_get,
        resolver=_public_dns,
    )
    assert len(seen_headers) == 2
    assert "Authorization" in seen_headers[0]
    assert "Authorization" not in seen_headers[1]
    assert "Cookie" not in seen_headers[1]
    assert seen_headers[1].get("X-Custom") == "keep"

    # 4. Mid-stream RequestException during body read wraps as HttpTransportError
    class _FailingStreamResp:
        status_code = 200
        headers: Dict[str, str] = {}

        def iter_content(self, chunk_size: int = 65536):
            yield b"partial"
            raise requests.exceptions.ChunkedEncodingError("stream dropped")

        def close(self) -> None:
            pass

    with pytest.raises(HttpTransportError, match="HTTP body read failed"):
        safe_http_get(
            "https://flaky.unit.invalid/page",
            http_get=lambda u, **kw: _FailingStreamResp(),
            resolver=_public_dns,
        )

    # 5. _PinnedIPHTTPAdapter connects directly to pinned IP while preserving Host header (no DNS re-lookup)
    received_host_headers: List[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            received_host_headers.append(str(self.headers.get("Host") or ""))
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"pinned-ok")

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        with requests.Session() as sess:
            sess.mount("http://", _PinnedIPHTTPAdapter(["127.0.0.1"]))
            resp = sess.get(f"http://unresolvable-pinned-host.unit.invalid:{port}/ping", timeout=5)
            assert resp.status_code == 200
            assert resp.text == "pinned-ok"
            assert received_host_headers == [f"unresolvable-pinned-host.unit.invalid:{port}"]
    finally:
        server.shutdown()
        server.server_close()
