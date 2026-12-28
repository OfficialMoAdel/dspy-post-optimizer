"""Regression tests for Phase R5 (layering, portable paths, caching, contracts) and Phase R6 (blind-spot audit)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from post_optimizer import helpers, mcp_server
from post_optimizer.config.container import build_container
from post_optimizer.constants import THREAD_NUMBERING_RESERVE
from post_optimizer.repositories.protocols import UNSET
from post_optimizer.repositories.sqlite.connection import _UNSET
from post_optimizer.services import packs, validation, workspaces
from post_optimizer.shared.text import phrase_pattern


def test_r5_headless_layering_and_lazy_imports_never_pull_ui_or_dspy() -> None:
    """Importing constants, shared.text, helpers, or mcp.schemas must not import ui, streamlit, or dspy."""
    code = (
        "import sys\n"
        "import post_optimizer.config.paths\n"
        "import post_optimizer.constants\n"
        "import post_optimizer.shared.text\n"
        "import post_optimizer.helpers\n"
        "import post_optimizer.controllers.mcp.schemas\n"
        "loaded = set(sys.modules.keys())\n"
        "assert 'post_optimizer.ui' not in loaded, f'UI leaked: {[m for m in loaded if m.startswith(\"post_optimizer.ui\")]}'\n"
        "assert 'streamlit' not in loaded, 'streamlit leaked'\n"
        "assert 'dspy' not in loaded, 'dspy leaked'\n"
        "assert 'dotenv' not in loaded, 'python-dotenv leaked into config.paths'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_r5_portable_paths_respect_env_overrides(tmp_path: Path) -> None:
    custom_data = tmp_path / "custom_data"
    custom_env = tmp_path / "custom.env"
    env = dict(os.environ)
    env["POST_OPTIMIZER_DATA_DIR"] = str(custom_data)
    env["POST_OPTIMIZER_ENV_FILE"] = str(custom_env)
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
    lines = proc.stdout.strip().splitlines()
    assert Path(lines[0]) == custom_data
    assert Path(lines[1]) == custom_env


def test_r5_phrase_pattern_lru_cache_public_unset_and_clean_all_exports() -> None:
    # 1. LRU cache returns identical compiled Pattern instance (#74)
    p1 = phrase_pattern("game-changer")
    p2 = phrase_pattern("game-changer")
    assert p1 is p2

    # 2. Shared public UNSET sentinel across protocols and SQLite connection (#64)
    assert _UNSET is UNSET

    # 3. No underscore-prefixed private names advertised in __all__, yet explicit attrs remain (#47, #58)
    assert not any(name.startswith("_") for name in helpers.__all__)
    assert not any(name.startswith("_") for name in mcp_server.__all__)
    assert callable(getattr(helpers, "_phrase_pattern"))
    assert callable(getattr(mcp_server, "_read_mcp_message"))


def test_r6_validation_crlf_split_workspace_dedupe_and_pack_sample_extension(
    tmp_path: Path,
) -> None:
    c = build_container(db_path=str(tmp_path / "r6.db"), data_dir=tmp_path)

    # 1. validate_post splits Windows CRLF multi-part drafts cleanly and uses THREAD_NUMBERING_RESERVE
    crlf_thread = "First punchy tweet about Docker.\r\n---\r\nSecond punchy tweet about SQLite WAL."
    val = validation.validate_post(
        crlf_thread,
        platform_id="x_thread",
        container=c,
    )
    assert val.is_valid is True
    assert val.max_chars == 280 - THREAD_NUMBERING_RESERVE

    # 2. create_workspace deduplicates repeated active_platforms preserving order
    ws = workspaces.create_workspace(
        "Dedupe Brand",
        active_platforms=["linkedin_post", "x_single", "linkedin_post", "x_single"],
        container=c,
    )
    assert ws.active_platforms == ["linkedin_post", "x_single"]

    # 3. extract_personal_pack_service rejects non-text file extensions like .env
    secret_env = tmp_path / "leak.env"
    secret_env.write_text("OPENROUTER_API_KEY=sk-secret\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported sample file type"):
        packs.extract_personal_pack_service(
            "My Voice",
            file_path=str(secret_env),
            container=c,
        )
