"""
Pluggable Register & Dialect Pack Loader (Phase 4 / v12 — pure Python, zero Streamlit).
Separates dialect register policy, platform tone shifts, code-switching rules, seed corpus,
preferred glossary, and drift rules completely from Python code so new dialects/domains
(Gulf, Levantine, White Arabic, or custom user packs) can be added as plain JSON files.
"""

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Set

from post_optimizer.constants import REGISTER_PACKS_DIR
from post_optimizer.models import RegisterPack
from post_optimizer.storage import atomic_write_json

logger = logging.getLogger(__name__)

BUNDLED_REGISTER_PACKS_DIR = Path(__file__).resolve().parents[1] / "register_packs"
_VALID_PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,59}$")


def slugify_pack_id(name: str, prefix: str = "personal_") -> str:
    """Build a safe, filesystem-clean Register Pack ID from English or Arabic names."""
    raw = (name or "").strip()
    slug = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    if slug:
        candidate = f"{prefix}{slug}" if prefix and not slug.startswith(prefix) else slug
        candidate = candidate[:60].strip("_-")
        if _VALID_PACK_ID_RE.match(candidate):
            return candidate
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    base_prefix = re.sub(r"[^a-z0-9_]+", "", (prefix or "personal_").lower()) or "personal_"
    return f"{base_prefix}{digest}"


def validate_pack_id(pack_id: str) -> str:
    """Ensure a Register Pack ID is safe (no path traversal or invalid filename characters)."""
    clean = (pack_id or "").strip().lower()
    if not _VALID_PACK_ID_RE.match(clean):
        raise ValueError(
            f"Invalid register pack id '{pack_id}'. Use 2–60 lowercase letters, digits, '_' or '-'."
        )
    return clean


def list_custom_register_pack_ids(custom_dir: Optional[str] = None) -> Set[str]:
    """Return IDs of user-created / custom Register Packs stored in `custom_dir`."""
    user_dir = Path(custom_dir) if custom_dir is not None else Path(REGISTER_PACKS_DIR)
    ids: Set[str] = set()
    for file_path in _iter_pack_files(user_dir):
        try:
            pack = load_register_pack_file(file_path)
            ids.add(pack.id)
        except Exception:
            continue
    return ids


def save_custom_register_pack(
    pack: RegisterPack,
    custom_dir: Optional[str] = None,
) -> Path:
    """Atomically save a validated custom RegisterPack JSON into `data/register_packs/`."""
    safe_id = validate_pack_id(pack.id)
    normalized_pack = pack.model_copy(update={"id": safe_id})
    user_dir = Path(custom_dir) if custom_dir is not None else Path(REGISTER_PACKS_DIR)
    target = (user_dir / f"{safe_id}.json").resolve()
    if user_dir.resolve() not in target.parents:
        raise ValueError(f"Unsafe target path for register pack '{safe_id}'.")
    atomic_write_json(str(target), normalized_pack.model_dump(mode="json"))
    return target


def delete_custom_register_pack(
    pack_id: str,
    custom_dir: Optional[str] = None,
    *,
    cleanup_db_refs: bool = True,
) -> bool:
    """
    Delete a custom Register Pack file from `custom_dir` (never deletes bundled packs).
    Matches both `{pack_id}.json/.yaml/.yml` filenames and files whose internal `pack.id`
    equals `pack_id`, then clears dangling workspace/settings references if no bundled pack
    with the same ID remains.
    """
    safe_id = validate_pack_id(pack_id)
    user_dir = Path(custom_dir) if custom_dir is not None else Path(REGISTER_PACKS_DIR)
    resolved_user_dir = user_dir.resolve()
    deleted = False

    for ext in (".json", ".yaml", ".yml"):
        candidate = (user_dir / f"{safe_id}{ext}").resolve()
        if resolved_user_dir in candidate.parents and candidate.is_file():
            candidate.unlink()
            deleted = True

    # Also locate custom pack files whose filename differs from internal `pack.id`
    for file_path in _iter_pack_files(user_dir):
        resolved_fp = file_path.resolve()
        if resolved_user_dir not in resolved_fp.parents:
            continue
        try:
            loaded = load_register_pack_file(file_path)
        except Exception:
            continue
        if (loaded.id or "").strip().lower() == safe_id:
            if file_path.is_file():
                file_path.unlink()
                deleted = True

    if deleted and cleanup_db_refs and get_register_pack(safe_id, custom_dir=custom_dir) is None:
        try:
            from post_optimizer.utils import clear_register_pack_references

            clear_register_pack_references(safe_id)
        except Exception:
            pass

    return deleted


def load_register_pack_file(path: Path) -> RegisterPack:
    """Load and validate one RegisterPack JSON (or YAML if PyYAML is installed) file."""
    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(raw_text)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                f"YAML register pack '{path.name}' requires PyYAML; use JSON for zero-dependency packs."
            ) from exc
        data = yaml.safe_load(raw_text)
    else:
        raise ValueError(f"Unsupported register pack extension: {path.suffix}")

    if not isinstance(data, dict):
        raise ValueError(f"Register pack '{path.name}' must contain a JSON/YAML object.")
    return RegisterPack.model_validate(data)


def _iter_pack_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    files = [
        p
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in (".json", ".yaml", ".yml")
    ]
    return files


def load_all_register_packs(
    custom_dir: Optional[str] = None,
    bundled_dir: Optional[Path] = None,
) -> Dict[str, RegisterPack]:
    """
    Load all bundled Register Packs and overlay any custom user packs from `custom_dir`.
    Custom packs with the same `id` override bundled packs cleanly.
    """
    packs: Dict[str, RegisterPack] = {}
    base_dir = bundled_dir if bundled_dir is not None else BUNDLED_REGISTER_PACKS_DIR
    user_dir = Path(custom_dir) if custom_dir is not None else Path(REGISTER_PACKS_DIR)

    for folder in (base_dir, user_dir):
        for file_path in _iter_pack_files(folder):
            try:
                pack = load_register_pack_file(file_path)
                packs[pack.id] = pack
            except Exception as exc:
                logger.warning("Skipping invalid register pack %s: %s", file_path, exc)

    return packs


def list_register_packs(
    custom_dir: Optional[str] = None,
    bundled_dir: Optional[Path] = None,
) -> List[RegisterPack]:
    """Return all available Register Packs sorted predictably (bundled flagship packs first, then by id)."""
    packs = load_all_register_packs(custom_dir=custom_dir, bundled_dir=bundled_dir)
    preferred_order = {
        "egyptian_tech_builder": 0,
        "egyptian_business_brand": 1,
        "white_arabic_tech": 2,
        "gulf_tech_business": 3,
        "levantine_creator": 4,
    }
    return sorted(
        packs.values(),
        key=lambda p: (preferred_order.get(p.id, 99), p.id),
    )


def get_register_pack(
    pack_id: Optional[str],
    custom_dir: Optional[str] = None,
    bundled_dir: Optional[Path] = None,
) -> Optional[RegisterPack]:
    """Resolve `pack_id` to a RegisterPack, or return None if empty or not found."""
    clean_id = (pack_id or "").strip()
    if not clean_id:
        return None
    packs = load_all_register_packs(custom_dir=custom_dir, bundled_dir=bundled_dir)
    return packs.get(clean_id)


def get_platform_register_shift(pack: RegisterPack, platform_id: str) -> str:
    """Return the platform-specific tone/register shift directive for `platform_id`."""
    if not pack or not pack.platform_register_shifts:
        return ""
    alias_map = {"single": "x_single", "thread": "x_thread"}
    resolved = alias_map.get(platform_id, platform_id)
    return (pack.platform_register_shifts.get(resolved) or "").strip()


def _prompt_warmth_label(warmth_id: str, dialect: str) -> str:
    """Avoid leaking 'egyptian' into non-Egyptian Register Pack prompts while preserving Egyptian IDs."""
    if warmth_id == "educated_egyptian" and dialect != "egyptian_colloquial":
        return "educated_colloquial"
    return warmth_id


def format_register_pack_context(
    pack: RegisterPack,
    platform_id: str,
    warmth_override: Optional[str] = None,
) -> str:
    """Format active Register Pack directives, platform tone shift, and code-switching policy for prompt injection."""
    effective_warmth = (warmth_override or "").strip() or pack.warmth_level
    prompt_warmth = _prompt_warmth_label(effective_warmth, pack.dialect)
    lines: List[str] = [
        f"Active Register Pack: {pack.name} (id={pack.id}, warmth={prompt_warmth})."
    ]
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
