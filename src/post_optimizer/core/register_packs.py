"""
Pluggable Register & Dialect Pack formatting and compatibility facade (pure Python, zero Streamlit).
Delegates filesystem persistence to `post_optimizer.repositories.register_pack_store` while
preserving `REGISTER_PACKS_DIR` / `BUNDLED_REGISTER_PACKS_DIR` monkeypatch seams and
prompt-formatting helpers.
"""

from pathlib import Path
from typing import Dict, List, Optional, Set

from post_optimizer.constants import REGISTER_PACKS_DIR
from post_optimizer.models import RegisterPack
from post_optimizer.platforms import PLATFORM_ALIASES
from post_optimizer.repositories.register_pack_store import (
    BUNDLED_REGISTER_PACKS_DIR,
    delete_custom_register_pack_files,
    load_register_pack_file,
    slugify_pack_id,
    validate_pack_id,
)
from post_optimizer.repositories.register_pack_store import (
    get_register_pack as _store_get_register_pack,
)
from post_optimizer.repositories.register_pack_store import (
    list_custom_register_pack_ids as _store_list_custom_ids,
)
from post_optimizer.repositories.register_pack_store import (
    list_register_packs as _store_list_register_packs,
)
from post_optimizer.repositories.register_pack_store import (
    load_all_register_packs as _store_load_all_register_packs,
)
from post_optimizer.repositories.register_pack_store import (
    save_custom_register_pack as _store_save_custom_register_pack,
)


def _effective_custom_dir(custom_dir: Optional[str]) -> str:
    return custom_dir if custom_dir is not None else REGISTER_PACKS_DIR


def _effective_bundled_dir(bundled_dir: Optional[Path]) -> Path:
    return bundled_dir if bundled_dir is not None else BUNDLED_REGISTER_PACKS_DIR


def list_custom_register_pack_ids(custom_dir: Optional[str] = None) -> Set[str]:
    """Return IDs of user-created / custom Register Packs stored in `custom_dir`."""
    return _store_list_custom_ids(custom_dir=_effective_custom_dir(custom_dir))


def save_custom_register_pack(
    pack: RegisterPack,
    custom_dir: Optional[str] = None,
) -> Path:
    """Atomically save a validated custom RegisterPack JSON into `data/register_packs/`."""
    return _store_save_custom_register_pack(
        pack, custom_dir=_effective_custom_dir(custom_dir)
    )


def delete_custom_register_pack(
    pack_id: str,
    custom_dir: Optional[str] = None,
    *,
    cleanup_db_refs: bool = True,
) -> bool:
    """
    Compatibility wrapper (Expand phase): deletes custom Register Pack file(s) via
    `repositories.register_pack_store` and, when `cleanup_db_refs=True` and no bundled pack
    with the same ID remains, clears dangling workspace/settings references in SQLite.
    """
    safe_id = validate_pack_id(pack_id)
    eff_custom = _effective_custom_dir(custom_dir)
    deleted = delete_custom_register_pack_files(safe_id, custom_dir=eff_custom)

    if (
        deleted
        and cleanup_db_refs
        and get_register_pack(safe_id, custom_dir=eff_custom) is None
    ):
        try:
            from post_optimizer.utils import clear_register_pack_references

            clear_register_pack_references(safe_id)
        except Exception:
            pass

    return deleted


def load_all_register_packs(
    custom_dir: Optional[str] = None,
    bundled_dir: Optional[Path] = None,
) -> Dict[str, RegisterPack]:
    """Load all bundled Register Packs and overlay any custom user packs from `custom_dir`."""
    return _store_load_all_register_packs(
        custom_dir=_effective_custom_dir(custom_dir),
        bundled_dir=_effective_bundled_dir(bundled_dir),
    )


def list_register_packs(
    custom_dir: Optional[str] = None,
    bundled_dir: Optional[Path] = None,
) -> List[RegisterPack]:
    """Return all available Register Packs sorted predictably (bundled flagship packs first, then by id)."""
    return _store_list_register_packs(
        custom_dir=_effective_custom_dir(custom_dir),
        bundled_dir=_effective_bundled_dir(bundled_dir),
    )


def get_register_pack(
    pack_id: Optional[str],
    custom_dir: Optional[str] = None,
    bundled_dir: Optional[Path] = None,
) -> Optional[RegisterPack]:
    """Resolve `pack_id` to a RegisterPack, or return None if empty or not found."""
    return _store_get_register_pack(
        pack_id,
        custom_dir=_effective_custom_dir(custom_dir),
        bundled_dir=_effective_bundled_dir(bundled_dir),
    )


def get_platform_register_shift(pack: RegisterPack, platform_id: str) -> str:
    """Return the platform-specific tone/register shift directive for `platform_id`."""
    if not pack or not pack.platform_register_shifts:
        return ""
    resolved = PLATFORM_ALIASES.get(platform_id, platform_id)
    return (pack.platform_register_shifts.get(resolved) or "").strip()


def prompt_warmth_label(warmth_id: str, dialect: str) -> str:
    """Avoid leaking 'egyptian' into non-Egyptian Register Pack prompts while preserving Egyptian IDs."""
    if warmth_id == "educated_egyptian" and dialect != "egyptian_colloquial":
        return "educated_colloquial"
    return warmth_id


def format_register_pack_context(
    pack: RegisterPack,
    platform_id: str,
    warmth_override: Optional[str] = None,
    *,
    dialect_override: Optional[str] = None,
    suppress_warmth: bool = False,
) -> str:
    """Format active Register Pack directives, platform tone shift, and code-switching policy for prompt injection."""
    if suppress_warmth:
        header = f"Active Register Pack: {pack.name} (id={pack.id})."
    else:
        effective_warmth = (warmth_override or "").strip() or pack.warmth_level
        label_dialect = (dialect_override or "").strip() or pack.dialect
        prompt_warmth = prompt_warmth_label(effective_warmth, label_dialect)
        header = f"Active Register Pack: {pack.name} (id={pack.id}, warmth={prompt_warmth})."
    lines: List[str] = [header]
    shift = get_platform_register_shift(pack, platform_id)
    if shift:
        lines.append(f"Platform Register Shift: {shift}")
    if pack.code_switching_policy and pack.code_switching_policy.strip():
        lines.append(f"Code-Switching Policy: {pack.code_switching_policy.strip()}")
    if pack.style_rules:
        lines.append("Register Style Rules:")
        for rule in pack.style_rules:
            clean_rule = str(rule).strip()
            if clean_rule:
                lines.append(f"- {clean_rule}")
    return "\n".join(lines)


__all__ = [
    "BUNDLED_REGISTER_PACKS_DIR",
    "REGISTER_PACKS_DIR",
    "slugify_pack_id",
    "validate_pack_id",
    "list_custom_register_pack_ids",
    "save_custom_register_pack",
    "delete_custom_register_pack",
    "load_register_pack_file",
    "load_all_register_packs",
    "list_register_packs",
    "get_register_pack",
    "get_platform_register_shift",
    "prompt_warmth_label",
    "format_register_pack_context",
]
