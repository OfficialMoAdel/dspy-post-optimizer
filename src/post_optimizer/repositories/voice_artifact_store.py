"""
Filesystem repository for compiled GEPA voice profile artifacts and `.meta.json` sidecars
(zero SQLite, zero `utils`, zero `dspy`, zero Streamlit).
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from post_optimizer.constants import (
    COMPILED_PROFILES_DIR,
    DEFAULT_WORKSPACE_ID,
    PROFILE_FILENAMES,
)
from post_optimizer.platforms import get_platform_profile
from post_optimizer.repositories.fs import atomic_write_json

_SAFE_WORKSPACE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_workspace_id_for_path(workspace_id: str) -> str:
    """Validate `workspace_id` to prevent directory traversal in artifact filenames."""
    ws = (workspace_id or DEFAULT_WORKSPACE_ID).strip() or DEFAULT_WORKSPACE_ID
    if not _SAFE_WORKSPACE_ID_RE.match(ws):
        raise ValueError(
            f"Invalid workspace_id '{workspace_id}' for voice profile path. "
            "Use 1–64 alphanumeric, '_' or '-' characters."
        )
    return ws


def get_profile_path(
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    base_dir: Optional[str] = None,
) -> str:
    """Resolve and ensure the directory for a `(workspace_id, platform_id)` compiled profile JSON."""
    root = Path(base_dir if base_dir is not None else COMPILED_PROFILES_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    prof = get_platform_profile(platform_id)
    fname = PROFILE_FILENAMES.get(prof.id, f"{prof.id}_voice.json")
    ws = validate_workspace_id_for_path(workspace_id)
    if ws != DEFAULT_WORKSPACE_ID:
        fname = f"{ws}__{fname}"
    target = (root / fname).resolve()
    if root not in target.parents:
        raise ValueError(f"Unsafe compiled profile path for workspace '{ws}'.")
    return str(target)


def get_meta_path(
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    base_dir: Optional[str] = None,
) -> str:
    """Resolve the `.meta.json` sidecar path for a compiled voice profile."""
    return str(
        Path(
            get_profile_path(
                platform_id, workspace_id=workspace_id, base_dir=base_dir
            )
        ).with_suffix(".meta.json")
    )


def read_json_dict(path: str) -> Optional[Dict[str, Any]]:
    """Read a JSON object from disk, returning `None` if missing, invalid, or non-dict."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def write_json_dict(path: str, payload: Dict[str, Any]) -> None:
    """Atomically write a JSON object to `path` with UTF-8 encoding."""
    atomic_write_json(path, payload, ensure_ascii=False)


def delete_profile_files(
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    base_dir: Optional[str] = None,
) -> bool:
    """Delete both the compiled profile JSON and its `.meta.json` sidecar from disk."""
    prof = get_platform_profile(platform_id)
    ws = validate_workspace_id_for_path(workspace_id)
    removed = False
    for p in (
        get_profile_path(prof.id, workspace_id=ws, base_dir=base_dir),
        get_meta_path(prof.id, workspace_id=ws, base_dir=base_dir),
    ):
        if os.path.exists(p):
            os.remove(p)
            removed = True
    return removed


class VoiceArtifactStore:
    """Filesystem store for compiled GEPA voice artifacts and sidecar metadata."""

    def __init__(self, *, base_dir: Optional[str] = None) -> None:
        self._base_dir = base_dir

    @property
    def base_dir(self) -> Optional[str]:
        return self._base_dir

    def profile_path(
        self, platform_id: str, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> str:
        return get_profile_path(
            platform_id, workspace_id=workspace_id, base_dir=self._base_dir
        )

    def meta_path(
        self, platform_id: str, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> str:
        return get_meta_path(
            platform_id, workspace_id=workspace_id, base_dir=self._base_dir
        )

    def delete_files(
        self, platform_id: str, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> bool:
        return delete_profile_files(
            platform_id, workspace_id=workspace_id, base_dir=self._base_dir
        )
