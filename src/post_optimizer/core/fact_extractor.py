"""
Deterministic and optional DSPy LLM fact extraction mapped to Fact Vault categories.
Pure core logic (zero HTTP, zero socket, zero Streamlit dependency).
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import dspy

from post_optimizer.constants import FACT_VAULT_CATEGORIES
from post_optimizer.helpers import (
    collect_lm_history_usage,
    extract_prediction_usage,
    snapshot_lm_history,
)
from post_optimizer.models import (
    IngestedFactCandidate,
    IngestResult,
    ModelPricing,
    TokenUsage,
)

_PRICING_RE = re.compile(
    r"(?:\$\s*\d|\d+\s*(?:usd|egp|sar|aed|eur|gbp|جنيه|ج\.م|ريال|درهم|دولار)"
    r"|\b\d+%\s*(?:off|discount)\b|خصم\s*\d+%|free\s+trial|pricing|per\s+month|/mo\b|السعر|باقة|اشتراك)",
    re.IGNORECASE,
)
_CONTACT_LINK_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.-]+|\b(?:dm|whatsapp|telegram|calendly|book\s+a\s+demo|link\s+in\s+bio)\b"
    r"|واتساب|الرسائل\s+الخاصة|راسلنا|ابعت\s+رسالة|تواصل\s+معنا)",
    re.IGNORECASE,
)
_AUDIENCE_RE = re.compile(
    r"(?:\b(?:built\s+for|designed\s+for|ideal\s+for|target\s+audience|for\s+(?:founders|developers|engineers|teams|creators|marketers|businesses|freelancers))\b"
    r"|مناسب\s+ل|مصمم\s+ل|الجمهور\s+المستهدف|لأصحاب\s+المشاريع|للمبرمجين|للمؤسسين)",
    re.IGNORECASE,
)
_METRIC_OR_FEATURE_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?(?:%|x|ms|s|kb|mb|gb|k|m)\b|\b(?:supports?|includes?|features?|built\s+with|zero|fast|automatic|offline|local)\b"
    r"|يدعم|مميزات|تلقائي|بدون|أسرع|يوفر)",
    re.IGNORECASE,
)


def extract_facts_deterministic(
    text: str,
    title: str = "",
    source_ref: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    max_facts: int = 10,
) -> Tuple[str, List[IngestedFactCandidate]]:
    """
    Extract verified factual candidates mapped to `FACT_VAULT_CATEGORIES` and build a concise
    source summary ready for Content Studio or Multi-Angle Campaign generation.
    """
    meta = metadata or {}
    candidates: List[IngestedFactCandidate] = []
    seen_content: set[str] = set()

    def _add(category: str, content: str) -> None:
        cleaned = re.sub(r"\s+", " ", (content or "").strip(" -•*"))
        if len(cleaned) < 8 or len(cleaned) > 320:
            return
        key = cleaned.lower()
        if key in seen_content or len(candidates) >= max_facts:
            return
        seen_content.add(key)
        cat = category if category in FACT_VAULT_CATEGORIES else FACT_VAULT_CATEGORIES[0]
        candidates.append(IngestedFactCandidate(category=cat, content=cleaned))

    if meta.get("description"):
        _add(
            "Product & Features",
            f"{title}: {meta['description']}" if title else str(meta["description"]),
        )
    if meta.get("homepage"):
        _add("Links & Contacts / DM", f"Official link: {meta['homepage']}")
    if source_ref.startswith(("http://", "https://")):
        _add("Links & Contacts / DM", f"Source reference: {source_ref}")

    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    for ln in lines:
        if len(candidates) >= max_facts:
            break
        if _PRICING_RE.search(ln):
            _add("Pricing & Offers", ln)
        elif _CONTACT_LINK_RE.search(ln):
            _add("Links & Contacts / DM", ln)
        elif _AUDIENCE_RE.search(ln):
            _add("Target Audience", ln)
        elif ln.startswith(("-", "*", "•")) or _METRIC_OR_FEATURE_RE.search(ln):
            _add("Product & Features", ln)

    if not candidates and lines:
        for ln in lines[:3]:
            _add("Product & Features", ln)

    summary_parts: List[str] = []
    if title:
        summary_parts.append(title)
    if candidates:
        summary_parts.append(
            "\n".join(f"- [{f.category}] {f.content}" for f in candidates[:6])
        )
    else:
        summary_parts.append((text or "")[:900].strip())

    summary = "\n\n".join(p for p in summary_parts if p).strip()[:1200]
    return summary, candidates


class FactVaultExtractor(dspy.Signature):
    """Extract concise, strictly grounded brand/product facts and a crisp drafting brief from
    source_text. NEVER invent prices, links, or metrics not explicitly present in source_text.
    Each fact line must use the format `[Category] Fact statement` where Category is one of:
    Product & Features | Pricing & Offers | Links & Contacts / DM | Target Audience | Brand Rules & Voice."""

    title: str = dspy.InputField(desc="Title of the imported document or link")
    source_text: str = dspy.InputField(
        desc="Cleaned text extracted from URL, Markdown/Obsidian, or PDF"
    )
    brief_summary: str = dspy.OutputField(
        desc="Concise 3-5 line drafting brief capturing the core value, numbers, and angle of the source"
    )
    fact_lines: List[str] = dspy.OutputField(
        desc="Up to 8 grounded factual items formatted as '[Category] concrete fact'"
    )


class FactExtractorModule(dspy.Module):
    """Optional DSPy LLM fact extractor that refines deterministic ingest results."""

    def __init__(self) -> None:
        super().__init__()
        self.extract = dspy.ChainOfThought(FactVaultExtractor)
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        title: str,
        source_text: str,
    ) -> Tuple[str, List[IngestedFactCandidate]]:
        self.last_usage = TokenUsage()
        pred = self.extract(
            title=title or "Imported Source",
            source_text=(source_text or "")[:8000],
        )
        self.last_usage = extract_prediction_usage(pred)
        brief = str(getattr(pred, "brief_summary", "") or "").strip()
        raw_lines = getattr(pred, "fact_lines", None) or []
        if isinstance(raw_lines, str):
            raw_lines = raw_lines.splitlines()
        elif not isinstance(raw_lines, (list, tuple)):
            raw_lines = [str(raw_lines)]

        parsed: List[IngestedFactCandidate] = []
        seen: set[str] = set()
        for line in raw_lines:
            if not isinstance(line, str):
                continue
            txt = line.strip(" -•*")
            if len(txt) < 4:
                continue
            m = re.match(r"^\[([^\]]+)\]\s*(.+)$", txt)
            if m:
                raw_cat, content = m.group(1).strip(), m.group(2).strip()
                cat = (
                    raw_cat
                    if raw_cat in FACT_VAULT_CATEGORIES
                    else FACT_VAULT_CATEGORIES[0]
                )
            else:
                cat, content = FACT_VAULT_CATEGORIES[0], txt
            if len(content) >= 4 and content.lower() not in seen:
                seen.add(content.lower())
                parsed.append(IngestedFactCandidate(category=cat, content=content))
                if len(parsed) >= 8:
                    break

        return brief, parsed


def _fresh_usage(mod: Any, pre_usage: Any) -> Optional[TokenUsage]:
    """Return `mod.last_usage` only when its object identity changed during the call.

    Identity comparison ensures stale usage from an earlier call on a reused or stub
    extractor is not double-counted; in-place mutation of `last_usage` is treated as stale.
    """
    post_usage = getattr(mod, "last_usage", None)
    return post_usage if post_usage is not pre_usage else None


def enrich_ingest_with_lm(
    result: IngestResult,
    lm: dspy.LM,
    adapter: Optional[Any] = None,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
    extractor: Optional[FactExtractorModule] = None,
) -> IngestResult:
    """Enrich an `IngestResult` with LLM-extracted summary and facts while keeping deterministic fallback."""
    mod = extractor or FactExtractorModule()
    pre_usage = getattr(mod, "last_usage", None)
    snap = snapshot_lm_history(lm)
    ctx = (
        dspy.context(lm=lm, adapter=adapter, track_usage=True)
        if adapter is not None
        else dspy.context(lm=lm, track_usage=True)
    )
    try:
        with ctx:
            brief, llm_facts = mod(title=result.title, source_text=result.raw_text)
    except Exception as exc:
        failed_usage = collect_lm_history_usage(
            snap,
            lm,
            fallback_usage=_fresh_usage(mod, pre_usage),
            pricing_map=pricing_map,
        )
        return result.model_copy(
            update={
                "warnings": [
                    *result.warnings,
                    f"AI fact refinement failed; kept deterministic facts: {exc}",
                ],
                "usage": result.usage + failed_usage,
            }
        )
    usage = collect_lm_history_usage(
        snap,
        lm,
        fallback_usage=_fresh_usage(mod, pre_usage),
        pricing_map=pricing_map,
    )
    return result.model_copy(
        update={
            "summary": brief or result.summary,
            "extracted_facts": llm_facts or result.extracted_facts,
            "usage": result.usage + usage,
        }
    )
