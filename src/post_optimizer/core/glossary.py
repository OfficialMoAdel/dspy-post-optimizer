"""
Preferred Glossary & Code-Switching Lexical Matcher (Phase 4 / v12 — pure Python, zero Streamlit).
Inspired by gr33ndata/targem's priority glossary architecture, extended for bilingual EN/AR
technical + business social content:
- Two-level merge: Register Pack defaults + Workspace overrides (workspace wins on conflict)
- Arabic normalization (diacritics, tatweel, alef variants, teh marbuta / alef maqsura)
- Lightweight English inflection matching (-s, -es, -ies, -ed, -ing, possessive 's)
- Deterministic ranking: (-priority, -matched_token_count, source.lower()), capped at top 5
"""

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from post_optimizer.constants import MAX_GLOSSARY_MATCHES
from post_optimizer.models import GlossaryEntry

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ALEF_RE = re.compile(r"[أإآٱ]")
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9/+\-.']*|[\u0600-\u06FF]+", re.UNICODE)
_ASCII_WORD_RE = re.compile(r"^[a-z0-9][a-z0-9/+\-.']*$", re.IGNORECASE)


def normalize_arabic_text(text: str) -> str:
    """Normalize Arabic text for robust matching (strips diacritics/tatweel, unifies alef/yeh/teh)."""
    if not text:
        return ""
    cleaned = _ARABIC_DIACRITICS_RE.sub("", text)
    cleaned = _ALEF_RE.sub("ا", cleaned)
    cleaned = cleaned.replace("ى", "ي").replace("ة", "ه")
    return cleaned


def normalize_phrase_key(text: str) -> str:
    """Canonical lowercase + Arabic-normalized phrase key for deduplication and override merging."""
    normalized = normalize_arabic_text((text or "").strip().lower())
    return re.sub(r"\s+", " ", normalized)


def tokenize_bilingual(text: str) -> List[str]:
    """Tokenize mixed Arabic/English text preserving tech tokens like CI/CD, SQLite, k8s, N+1."""
    if not text:
        return []
    normalized = normalize_arabic_text(text)
    tokens: List[str] = []
    for raw in _TOKEN_RE.findall(normalized):
        tok = raw.strip(".-'").lower()
        if tok:
            tokens.append(tok)
    return tokens


def _english_inflection_forms(word: str) -> Set[str]:
    """Generate lightweight English morphological variants (plural, -ed, -ing, possessive 's)."""
    forms: Set[str] = {word}
    if not _ASCII_WORD_RE.match(word) or len(word) < 2:
        return forms

    base = word[:-2] if word.endswith("'s") and len(word) > 3 else word
    forms.add(base)
    forms.add(f"{base}'s")
    forms.add(f"{base}s")

    if base.endswith(("s", "x", "z", "ch", "sh")):
        forms.add(f"{base}es")
    if base.endswith("y") and len(base) > 2 and base[-2] not in "aeiou":
        forms.add(f"{base[:-1]}ies")
        forms.add(f"{base[:-1]}ied")
    if base.endswith("ies") and len(base) > 3:
        forms.add(f"{base[:-3]}y")
    if base.endswith("es") and len(base) > 3:
        forms.add(base[:-2])
    if base.endswith("s") and not base.endswith("ss") and len(base) > 2:
        forms.add(base[:-1])

    if base.endswith("e") and len(base) > 2:
        forms.add(f"{base}d")
        forms.add(f"{base[:-1]}ing")
    else:
        forms.add(f"{base}ed")
        forms.add(f"{base}ing")

    if base.endswith("ing") and len(base) > 4:
        stem = base[:-3]
        forms.add(stem)
        forms.add(f"{stem}e")
    if base.endswith("ed") and len(base) > 3:
        stem = base[:-2]
        forms.add(stem)
        forms.add(f"{stem}e")

    return forms


_ARABIC_PROCLITICS: Tuple[str, ...] = (
    "وال",
    "فال",
    "بال",
    "كال",
    "لل",
    "ال",
    "و",
    "ف",
    "ب",
    "ل",
)


def _tokens_match(query_tok: str, form_tok: str) -> bool:
    if query_tok == form_tok:
        return True
    if _ASCII_WORD_RE.match(query_tok) and _ASCII_WORD_RE.match(form_tok):
        return bool(_english_inflection_forms(query_tok) & _english_inflection_forms(form_tok))
    if not _ASCII_WORD_RE.match(query_tok) and not _ASCII_WORD_RE.match(form_tok):
        f_base = form_tok[2:] if form_tok.startswith("ال") and len(form_tok) >= 4 else form_tok
        q_base = query_tok[2:] if query_tok.startswith("ال") and len(query_tok) >= 4 else query_tok
        if q_base == f_base:
            return True
        if len(f_base) >= 3 and any(query_tok == f"{pref}{f_base}" for pref in _ARABIC_PROCLITICS):
            return True
    return False


def _match_phrase_tokens(query_tokens: List[str], phrase_tokens: List[str]) -> bool:
    """Return True if `phrase_tokens` appears consecutively inside `query_tokens`."""
    n = len(phrase_tokens)
    if n == 0 or n > len(query_tokens):
        return False
    for start in range(len(query_tokens) - n + 1):
        if all(
            _tokens_match(query_tokens[start + offset], phrase_tokens[offset])
            for offset in range(n)
        ):
            return True
    return False


def merge_glossary_entries(
    pack_entries: Optional[Sequence[GlossaryEntry]] = None,
    workspace_entries: Optional[Sequence[GlossaryEntry]] = None,
) -> List[GlossaryEntry]:
    """
    Merge Register Pack defaults with Workspace overrides.
    Workspace entries win when normalized `source` matches a pack entry.
    If duplicate entries share the same normalized `source` within either source
    (pack or workspace), the highest-priority entry is kept rather than letting
    a trailing lower-priority duplicate shadow it.
    """
    merged: Dict[str, GlossaryEntry] = {}
    for entry in pack_entries or []:
        key = normalize_phrase_key(entry.source)
        if not key:
            continue
        prev = merged.get(key)
        if prev is None or int(entry.priority) > int(prev.priority):
            merged[key] = entry
    ws_merged: Dict[str, GlossaryEntry] = {}
    for entry in workspace_entries or []:
        key = normalize_phrase_key(entry.source)
        if not key:
            continue
        prev = ws_merged.get(key)
        if prev is None or int(entry.priority) > int(prev.priority):
            ws_merged[key] = entry
    merged.update(ws_merged)
    return list(merged.values())


def match_glossary_entries(
    query_text: str,
    entries: Sequence[GlossaryEntry],
    max_matches: int = MAX_GLOSSARY_MATCHES,
) -> List[GlossaryEntry]:
    """
    Conditionally match glossary entries against `query_text`.
    Checks `source` and all `variants` (plus `target` for keep_english protection when
    the user already typed the English term), deduplicates by `(source, target)`, sorts by
    `(-priority, -matched_token_count, source.lower())`, and caps at `max_matches`.
    """
    if not query_text or not entries or max_matches <= 0:
        return []

    query_tokens = tokenize_bilingual(query_text)
    if not query_tokens:
        return []
    normalized_query_str = normalize_phrase_key(query_text)

    best_hits: Dict[Tuple[str, str], Tuple[int, GlossaryEntry]] = {}
    for entry in entries:
        candidate_forms: List[str] = [entry.source] + list(entry.variants or [])
        if entry.target:
            candidate_forms.append(entry.target)

        best_len = 0
        for form in candidate_forms:
            form_tokens = tokenize_bilingual(form)
            if not form_tokens:
                continue
            matched = _match_phrase_tokens(query_tokens, form_tokens)
            # Fallback for hyphenated/slash tokens or Arabic attached prefixes like بـ/و/لـ
            if not matched and len(form_tokens) == 1 and len(form_tokens[0]) >= 3:
                norm_form = normalize_phrase_key(form)
                if norm_form and not _ASCII_WORD_RE.match(norm_form):
                    # Arabic attached prefix check (e.g. "بواتساب", "والعميل", "للعميل")
                    for qt in query_tokens:
                        if qt.endswith(norm_form) and len(qt) - len(norm_form) <= 2:
                            matched = True
                            break
                elif norm_form and norm_form in normalized_query_str and (
                    "/" in norm_form or "-" in norm_form
                ):
                    matched = True

            if matched:
                best_len = max(best_len, len(form_tokens))

        if best_len > 0:
            dedup_key = (
                normalize_phrase_key(entry.source),
                normalize_phrase_key(entry.target),
            )
            prev = best_hits.get(dedup_key)
            if prev is None or (entry.priority, best_len) > (prev[1].priority, prev[0]):
                best_hits[dedup_key] = (best_len, entry)

    ranked = sorted(
        best_hits.values(),
        key=lambda pair: (
            -int(pair[1].priority),
            -int(pair[0]),
            pair[1].source.lower(),
        ),
    )
    return [entry for _, entry in ranked[:max_matches]]


def format_glossary_for_prompt(matched_entries: Sequence[GlossaryEntry]) -> str:
    """Format matched glossary rules into a compact, unambiguous prompt block."""
    if not matched_entries:
        return ""

    lines: List[str] = [
        "PREFERRED TERMINOLOGY & CODE-SWITCHING (Apply when these terms appear):"
    ]
    for entry in matched_entries:
        if entry.kind == "keep_english":
            lines.append(
                f"- Keep `{entry.target}` in exact English script (do NOT translate or Arabize '{entry.source}')."
            )
        elif entry.kind == "brand_term":
            lines.append(
                f"- Use exact brand term `{entry.target}` for '{entry.source}'."
            )
        else:
            lines.append(
                f"- Prefer natural Arabic `{entry.target}` instead of '{entry.source}'."
            )
    return "\n".join(lines)
