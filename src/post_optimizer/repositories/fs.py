"""Atomic filesystem persistence helpers (zero Streamlit, zero SQLite)."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from post_optimizer.repositories.errors import StorageError


def atomic_write_json(path: str, payload: Any, ensure_ascii: bool = False) -> None:
    """Atomically write JSON via temp file + fsync + os.replace to prevent file truncation."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            json.dump(payload, tmp_file, indent=2, ensure_ascii=ensure_ascii)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, str(target))
    except Exception as e:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise StorageError(f"Failed to write {path}: {e}") from e
