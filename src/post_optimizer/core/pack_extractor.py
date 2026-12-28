"""
Personal Dialect Pack Extractor (Phase 5.2 — pure Python, zero Streamlit, zero scikit-learn).
Turns 3–10 past posts, notes, or transcripts from a creator or brand into a ready-to-use,
validated `RegisterPack` JSON saved in `data/register_packs/`:
- Automatically detects regional dialect (Egyptian / Gulf / Levantine / White Arabic / Formal MSA)
  and Warmth / Register Dial level using deterministic lexical cues + Char 4-gram calibration
- Extracts recurring English technical/brand code-switching terms into a priority `Preferred Glossary`
- Builds authentic `Seed Corpus` pairs directly from the user's real writing
- Optional `dspy.ChainOfThought` enrichment (`use_ai=True`) refines style rules, reconstructed raw
  idea notes, and domain glossary with 100% safe deterministic fallback if a free model omits fields
"""

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import dspy

from post_optimizer.constants import GLOSSARY_KINDS, WARMTH_LEVEL_ORDER
from post_optimizer.core.drift_gate import (
    _DEFAULT_CLASSIFIER,
    DEFAULT_ANTI_BOT_PATTERNS,
    count_arabic_letters,
    is_colloquial_dialect,
)
from post_optimizer.core.glossary import (
    merge_glossary_entries,
    normalize_arabic_text,
    normalize_phrase_key,
)
from post_optimizer.core.register_packs import (
    get_register_pack,
    save_custom_register_pack,
    slugify_pack_id,
    validate_pack_id,
)
from post_optimizer.helpers import (
    collect_lm_history_usage,
    extract_prediction_usage,
    snapshot_lm_history,
)
from post_optimizer.models import (
    DriftRulesConfig,
    GlossaryEntry,
    PersonalPackExtractionResult,
    RegisterPack,
    SeedCorpusPair,
    TokenUsage,
)
from post_optimizer.platforms import ARABIC_DIALECT_PRESETS

MIN_PERSONAL_PACK_SAMPLES = 3
MAX_PERSONAL_PACK_SAMPLES = 10

_DELIMITER_RE = re.compile(r"(?m)^\s*---+\s*$")
_MULTI_BLANK_RE = re.compile(r"\n\s*\n\s*\n+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HANDLE_RE = re.compile(r"@[A-Za-z0-9_]+")
# Matches multi-word Title/Tech English phrases (e.g. "Docker Compose", "SQLite WAL", "Cold Brew")
# or single technical tokens/acronyms ("API", "CI/CD", "VPS", "FastAPI", "N+1", "SaaS", "DM").
_ENGLISH_PHRASE_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:[A-Z][A-Za-z0-9/+\-]*(?:\s+[A-Z][A-Za-z0-9/+\-]*){1,2}"
    r"|[A-Z]{2,}(?:/[A-Z]{2,})?"
    r"|[A-Za-z]+[A-Z][A-Za-z0-9]*"
    r"|[A-Za-z]{2,}(?:[/+\-][A-Za-z0-9]+)+)"
    r"(?![A-Za-z0-9_])"
)
_ENGLISH_WORD_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9/+\-]{2,}(?![A-Za-z0-9_])")

_ENGLISH_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "your",
        "you",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "all",
        "can",
        "will",
        "just",
        "more",
        "one",
        "two",
        "new",
        "out",
        "how",
        "why",
        "what",
        "when",
        "where",
        "who",
        "our",
        "their",
        "about",
        "into",
        "over",
        "after",
        "before",
        "http",
        "https",
        "www",
        "com",
        "org",
        "net",
    }
)

_EGYPTIAN_CUES: Tuple[str, ...] = (
    "عشان",
    "علشان",
    "دلوقتي",
    "كده",
    "بتاع",
    "بتاعة",
    "إحنا",
    "احنا",
    "مفيش",
    "مش",
    "ليه",
    "إزاي",
    "ازاي",
    "خالص",
    "أوي",
    "اوي",
    "جنيه",
    "القاهرة",
    "الزتونة",
    "بيخلص",
    "بتضيع",
    "بتاخد",
    "هتلاقي",
    "عايز",
    "عاوز",
)

_GULF_CUES: Tuple[str, ...] = (
    "الحين",
    "ترى",
    "عشان كذا",
    "هالشي",
    "هالأسبوع",
    "يبي",
    "تبي",
    "نبي",
    "مو",
    "زين",
    "شيّك",
    "شيك على",
    "وش",
    "سوالف",
    "الرياض",
    "جدة",
    "دبي",
    "ريال",
    "درهم",
    "كذا",
)

_LEVANTINE_CUES: Tuple[str, ...] = (
    "هيك",
    "عشان هيك",
    "كرمال",
    "كتير",
    "شو",
    "يلي",
    "حدا",
    "ما حدا",
    "بدك",
    "بدي",
    "منيح",
    "هلا",
    "هلّق",
    "بلّش",
    "نبلّش",
    "عم",
    "ناطر",
    "عمّان",
    "بيروت",
    "دمشق",
    "قدّام",
    "لقدّام",
)

_BRAND_SALES_CUES: Tuple[str, ...] = (
    "dm",
    "واتساب",
    "طلب",
    "التوصيل",
    "شحن",
    "احجز",
    "اطلب",
    "خصم",
    "السعر",
    "العميل",
    "العملاء",
    "مقاس",
    "خامة",
    "قطعة",
    "باقة",
    "الرسايل",
    "الرسائل",
)

_TECH_CUES: Tuple[str, ...] = (
    "api",
    "vps",
    "docker",
    "sqlite",
    "ci/cd",
    "kubernetes",
    "k8s",
    "pr",
    "llm",
    "mcp",
    "python",
    "sql",
    "git",
    "deploy",
    "production",
    "latency",
    "backend",
    "server",
    "سيرفر",
    "كود",
    "برمجة",
    "مبرمج",
    "برمجي",
    "برمجية",
)

_MODERN_ARABIC_CUES: Tuple[str, ...] = (
    "الذي",
    "التي",
    "الذين",
    "عندما",
    "حيث",
    "دون",
    "أصبح",
    "أصبحت",
    "يصبح",
    "بسبب",
    "لذلك",
    "أيضاً",
    "فقط",
    "قبل أن",
    "بعد أن",
    "إذا كان",
    "لا أحد",
    "في النهاية",
    "تبيّن",
    "دائماً",
    "أولاً",
    "من أجل",
    "علاوة على ذلك",
    "وبالتالي",
    "ينبغي",
    "سوف",
    "يمكن",
)


def _normalize_sample_list(raw_samples: Sequence[str]) -> List[str]:
    """Strip, enforce minimum sample length (>= 15 chars), deduplicate, and cap to MAX_PERSONAL_PACK_SAMPLES."""
    cleaned: List[str] = []
    seen: set[str] = set()
    for chunk in raw_samples:
        item = str(chunk or "").replace("\r\n", "\n").strip()
        if len(item) < 15:
            continue
        key = normalize_phrase_key(item[:160])
        if key and key not in seen:
            seen.add(key)
            cleaned.append(item)
    return cleaned[:MAX_PERSONAL_PACK_SAMPLES]


def parse_sample_posts(raw_text: str) -> List[str]:
    """
    Split pasted user posts / notes / transcripts into individual cleaned samples.
    Supports explicit `---` lines (recommended) or blank-line-separated blocks.
    """
    text = (raw_text or "").replace("\r\n", "\n").strip()
    if not text:
        return []

    if _DELIMITER_RE.search(text):
        chunks = _DELIMITER_RE.split(text)
    elif _MULTI_BLANK_RE.search(text):
        chunks = _MULTI_BLANK_RE.split(text)
    else:
        para_chunks = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks = para_chunks if len(para_chunks) >= MIN_PERSONAL_PACK_SAMPLES else [text]

    return _normalize_sample_list(chunks)


_ASCII_WORD_CHAR_RE = re.compile(r"[a-z0-9_]")
_ARABIC_WORD_CHAR_RE = re.compile(r"[\u0621-\u064A]")


def _compile_cue_pattern(
    cue: str, *, allow_noun_proclitics: bool = False
) -> re.Pattern[str]:
    """
    Compile a word-boundary-aware pattern on normalized lowercase text so short cues
    never fire as false-positive substrings (e.g. 'مش' in 'مشكلة', 'ليه' in 'عليه',
    'زين' in 'تخزين', 'ترى' in 'تريد', 'pr' in 'price', 'dm' in 'admin', 'git' in 'digital').
    """
    norm_cue = normalize_arabic_text(cue.lower()).strip()
    if not norm_cue:
        return re.compile(r"(?!)")

    parts = [re.escape(tok) for tok in norm_cue.split()]
    body = r"\s+".join(parts)
    first_ch = norm_cue[0]
    last_ch = norm_cue[-1]

    if _ASCII_WORD_CHAR_RE.match(first_ch):
        prefix = r"(?<![a-z0-9_])"
    elif _ARABIC_WORD_CHAR_RE.match(first_ch):
        if allow_noun_proclitics:
            if norm_cue.startswith("ال") and len(norm_cue) >= 4:
                # Allow attaching و/ف/ب/ل onto definite-article cues (والسعر / بالسعر / للعميل)
                stem = re.escape(norm_cue[2:]) if len(parts) == 1 else body[2:]
                body = f"(?:ال|وال|فال|بال|كال|لل)?{stem}"
                prefix = r"(?<![\u0621-\u064A])"
            else:
                prefix = r"(?<![\u0621-\u064A])(?:وال|فال|بال|كال|لل|ال|[وفبل])?"
        else:
            # Dialect function words & cities: allow optional و/ف (or ب on cities/multi-char nouns)
            if first_ch in ("و", "ف"):
                prefix = r"(?<![\u0621-\u064A])"
            elif first_ch in ("ب", "ل"):
                prefix = r"(?<![\u0621-\u064A])[وف]?"
            else:
                prefix = r"(?<![\u0621-\u064A])[وف]?"
    else:
        prefix = ""

    if _ASCII_WORD_CHAR_RE.match(last_ch):
        suffix = r"(?![a-z0-9_])"
    elif _ARABIC_WORD_CHAR_RE.match(last_ch):
        suffix = r"(?![\u0621-\u064A])"
    else:
        suffix = ""

    return re.compile(f"{prefix}{body}{suffix}")


def _count_cue_hits(
    normalized_text: str,
    cues: Sequence[str],
    *,
    allow_noun_proclitics: bool = False,
) -> int:
    hits = 0
    for cue in cues:
        pat = _compile_cue_pattern(cue, allow_noun_proclitics=allow_noun_proclitics)
        if pat.search(normalized_text):
            hits += 1
    return hits


def detect_dialect_and_warmth(
    samples: Sequence[str],
) -> Tuple[str, str, Dict[str, Any]]:
    """
    Deterministically detect regional Arabic dialect, domain, and warmth level from sample posts.
    Returns `(dialect, warmth_level, diagnostics)`.
    """
    joined = "\n\n".join(samples)
    norm = normalize_arabic_text(joined.lower())
    arabic_chars = count_arabic_letters(joined)

    egy_hits = _count_cue_hits(norm, _EGYPTIAN_CUES)
    gulf_hits = _count_cue_hits(norm, _GULF_CUES)
    lev_hits = _count_cue_hits(norm, _LEVANTINE_CUES)
    modern_hits = _count_cue_hits(norm, _MODERN_ARABIC_CUES)
    brand_hits = _count_cue_hits(norm, _BRAND_SALES_CUES, allow_noun_proclitics=True)
    tech_hits = _count_cue_hits(norm, _TECH_CUES, allow_noun_proclitics=True)

    egy_prob: Optional[float] = None
    if arabic_chars >= 80:
        egy_prob, _ = _DEFAULT_CLASSIFIER.score(joined)

    # Regional dialect winner
    regional_scores = {
        "egyptian_colloquial": egy_hits,
        "gulf_colloquial": gulf_hits,
        "levantine_colloquial": lev_hits,
    }
    best_region, best_hits = max(regional_scores.items(), key=lambda kv: kv[1])

    if best_hits >= 2:
        dialect = best_region
    elif best_hits == 1 and (best_region != "egyptian_colloquial" or (egy_prob or 0.5) >= 0.45):
        dialect = best_region
    elif egy_prob is not None and egy_prob <= 0.15:
        dialect = "formal_msa"
    elif modern_hits >= 2:
        # Clean pan-Arab White Arabic / modern Arabic with zero regional colloquial cues
        dialect = "professional_modern"
    elif egy_prob is not None and egy_prob >= 0.70 and modern_hits == 0:
        dialect = "egyptian_colloquial"
    else:
        dialect = "professional_modern"

    domain = (
        "tech_it"
        if tech_hits >= brand_hits and tech_hits >= 2
        else ("business_brand" if brand_hits >= 2 else "personal_creator")
    )

    if dialect == "formal_msa":
        warmth = "formal_calm"
    elif dialect == "professional_modern":
        warmth = "white_arabic"
    elif domain == "business_brand" or (brand_hits >= 3 and brand_hits > tech_hits):
        warmth = "warm_brand"
    elif dialect == "levantine_colloquial" and tech_hits < 2:
        warmth = "warm_brand"
    else:
        warmth = "educated_egyptian"

    return dialect, warmth, {
        "arabic_chars": arabic_chars,
        "egyptian_hits": egy_hits,
        "gulf_hits": gulf_hits,
        "levantine_hits": lev_hits,
        "modern_hits": modern_hits,
        "brand_hits": brand_hits,
        "tech_hits": tech_hits,
        "egyptian_prob": egy_prob,
        "domain": domain,
    }


def extract_code_switching_glossary(
    samples: Sequence[str],
    max_terms: int = 12,
) -> List[GlossaryEntry]:
    """
    Extract recurring or technical English / brand code-switching terms from sample posts
    into `GlossaryEntry` rules so the generator preserves them verbatim.
    Avoids duplicating single sub-tokens (e.g. `Docker`, `Compose`, `SQLite`, `WAL`)
    when they only occur inside an already-captured multi-word phrase (`Docker Compose`, `SQLite WAL`).
    """
    cleaned_samples = [
        _HANDLE_RE.sub(" ", _URL_RE.sub(" ", s)) for s in samples
    ]
    joined = "\n".join(cleaned_samples)
    has_arabic = count_arabic_letters(joined) >= 20

    term_counts: Counter[str] = Counter()
    canonical_surface: Dict[str, str] = {}
    multi_word_spans: List[Tuple[int, int]] = []

    for match in _ENGLISH_PHRASE_RE.finditer(joined):
        surface = match.group(0).strip()
        key = surface.lower()
        if key in _ENGLISH_STOPWORDS or len(surface) < 2:
            continue
        if " " in surface:
            multi_word_spans.append((match.start(), match.end()))
        term_counts[key] += 2  # Boost multi-word/acronym/CamelCase technical tokens
        if key not in canonical_surface or surface[0].isupper():
            canonical_surface[key] = surface

    def _inside_multi_word_phrase(start: int, end: int) -> bool:
        return any(s <= start and end <= e for s, e in multi_word_spans)

    for match in _ENGLISH_WORD_RE.finditer(joined):
        if _inside_multi_word_phrase(match.start(), match.end()):
            continue
        surface = match.group(0).strip()
        key = surface.lower()
        if key in _ENGLISH_STOPWORDS:
            continue
        if key in canonical_surface:
            term_counts[key] += 1
            continue
        term_counts[key] += 1
        canonical_surface[key] = surface

    ranked_terms: List[Tuple[int, str, str]] = []
    for key, score in term_counts.items():
        surface = canonical_surface[key]
        is_acronym_or_camel = (
            surface.isupper()
            or any(c.isupper() for c in surface[1:])
            or "/" in surface
            or "+" in surface
            or " " in surface
        )
        is_arabic_embedded_proper_noun = (
            has_arabic and surface[0].isupper() and len(surface) >= 4
        )
        if not is_acronym_or_camel and not is_arabic_embedded_proper_noun and score < 2:
            continue
        bonus = 4 if is_acronym_or_camel else (2 if is_arabic_embedded_proper_noun else 0)
        priority = min(96, 82 + min(12, score * 2) + bonus)
        ranked_terms.append((priority, key, surface))

    ranked_terms.sort(key=lambda item: (-item[0], item[1]))
    entries: List[GlossaryEntry] = []
    for priority, key, surface in ranked_terms[:max_terms]:
        entries.append(
            GlossaryEntry(
                source=key,
                target=surface,
                variants=[surface] if surface != key else [],
                kind="keep_english",
                priority=priority,
            )
        )
    return entries


def _reference_pack_for_dialect(dialect: str, domain: str) -> Optional[RegisterPack]:
    if dialect == "egyptian_colloquial":
        ref_id = "egyptian_business_brand" if domain == "business_brand" else "egyptian_tech_builder"
    elif dialect == "gulf_colloquial":
        ref_id = "gulf_tech_business"
    elif dialect == "levantine_colloquial":
        ref_id = "levantine_creator"
    else:
        ref_id = "white_arabic_tech"
    return get_register_pack(ref_id)


def _fallback_input_note(sample: str, idx: int) -> str:
    """Create a concise raw-idea prompt note from a user sample post when no LLM is used."""
    lines = [ln.strip() for ln in sample.splitlines() if ln.strip()]
    first = lines[0] if lines else sample.strip()
    snippet = first[:130].rstrip(".,،:;-— ")
    return f"فكرة منشور شخصي #{idx + 1}: {snippet}"


def _build_heuristic_style_rules(
    samples: Sequence[str],
    dialect: str,
    warmth_level: str,
    eng_terms: Sequence[str],
) -> List[str]:
    avg_len = sum(len(s) for s in samples) / max(1, len(samples))
    avg_paras = sum(len([p for p in s.split("\n\n") if p.strip()]) for s in samples) / max(
        1, len(samples)
    )
    dialect_preset = ARABIC_DIALECT_PRESETS.get(dialect)
    dialect_label = dialect_preset.label if dialect_preset else dialect

    rules: List[str] = [
        f"اكتب بصوت الكاتب الشخصي بلهجة '{dialect_label}' وبمستوى دفء '{warmth_level}' كما في أمثلة Seed Corpus المرفقة دون تصنّع.",
    ]
    if avg_len <= 240:
        rules.append(
            "حافظ على الإيقاع القصير والمباشر في جمل مضغوطة تضرب الفكرة من أول سطر بلا مقدمات طويلة."
        )
    elif avg_paras >= 2.2:
        rules.append(
            "قسّم المنشور إلى فقرات قصيرة مريحة للعين (سطر افتتاحي جاذب ← تفاصيل أو تجربة ملموسة ← خلاصة أو دعوة هادئة)."
        )
    else:
        rules.append(
            "اكتب بتسلسل واضح ومباشر يركّز على التفاصيل الملموسة والأرقام الحقيقية بدل الكلام الإنشائي العام."
        )

    if eng_terms:
        sample_terms = ", ".join(eng_terms[:6])
        rules.append(
            f"حافظ على المصطلحات الإنجليزية والبراندية التي يستخدمها الكاتب كما هي ({sample_terms}) بدون تعريب متكلف."
        )
    rules.append(
        "امنع تماماً تراكيب الذكاء الاصطناعي المعلّبة (في عالم اليوم المتسارع، ليس مجرد X بل هو Y، يُعدّ بمثابة، إطلاق العنان، وفي الختام)."
    )
    return rules


def _parse_llm_glossary_lines(raw_lines: Sequence[str]) -> List[GlossaryEntry]:
    entries: List[GlossaryEntry] = []
    for raw in raw_lines or []:
        line = str(raw or "").strip().lstrip("-*• ")
        if "->" not in line:
            continue
        left, right = line.split("->", 1)
        source = left.strip().strip("`\"'")
        parts = [p.strip() for p in right.split("|")]
        target = parts[0].strip().strip("`\"'") if parts else ""
        kind = parts[1].strip().lower() if len(parts) > 1 and parts[1].strip().lower() in GLOSSARY_KINDS else "keep_english"
        priority = 85
        if len(parts) > 2:
            try:
                priority = max(1, min(100, int(re.sub(r"[^\d]", "", parts[2]) or "85")))
            except ValueError:
                priority = 85
        if source and target:
            entries.append(
                GlossaryEntry(
                    source=source,
                    target=target,
                    variants=[target] if target.lower() != source.lower() else [],
                    kind=kind,  # type: ignore[arg-type]
                    priority=priority,
                )
            )
    return entries


class ExtractPersonalDialectProfile(dspy.Signature):
    """Analyze 3–10 real past social posts written by one author and extract their authentic
    Personal Dialect & Register Pack. Stay faithful to how the author ACTUALLY writes (dialect,
    warmth, sentence cadence, English code-switching terms). Do NOT invent clichés or force slang."""

    pack_name: str = dspy.InputField(desc="Desired display name for the personal register pack")
    sample_posts: str = dspy.InputField(
        desc="Numbered real posts/notes written by the author"
    )
    detected_dialect_hint: str = dspy.InputField(
        desc="Heuristic dialect & warmth hint from deterministic analyzer"
    )
    detected_english_terms: str = dspy.InputField(
        desc="Comma-separated English/brand terms spotted in the author's posts"
    )
    dialect: str = dspy.OutputField(
        desc="One of: egyptian_colloquial, gulf_colloquial, levantine_colloquial, professional_modern, formal_msa"
    )
    warmth_level: str = dspy.OutputField(
        desc="One of: formal_calm, white_arabic, educated_egyptian, warm_brand"
    )
    description: str = dspy.OutputField(
        desc="Concise 1–2 sentence description of this author's real voice and register"
    )
    style_rules: List[str] = dspy.OutputField(
        desc="3–5 concrete voice/cadence rules capturing how this author writes (no generic AI clichés)"
    )
    code_switching_policy: str = dspy.OutputField(
        desc="Short rule explaining which technical/brand terms stay in English and what stays in natural Arabic"
    )
    glossary_items: List[str] = dspy.OutputField(
        desc="Up to 10 lines formatted as: source -> target | kind | priority (kind: keep_english|prefer_arabic|brand_term)"
    )
    reconstructed_inputs: List[str] = dspy.OutputField(
        desc="One concise raw-idea prompt note per sample post (same count and order as sample_posts)"
    )


class PersonalDialectExtractorModule(dspy.Module):
    """DSPy module extracting a validated Personal RegisterPack from 3–10 author samples."""

    def __init__(self) -> None:
        super().__init__()
        self.extractor = dspy.ChainOfThought(ExtractPersonalDialectProfile)
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        pack_name: str,
        samples: Sequence[str],
        pack_id: Optional[str] = None,
        default_platform_id: Optional[str] = None,
        use_ai: bool = True,
    ) -> Tuple[RegisterPack, Dict[str, Any]]:
        self.last_usage = TokenUsage()
        clean_name = (pack_name or "").strip() or "My Personal Voice"
        clean_samples = [str(s).strip() for s in samples if str(s).strip()]
        if len(clean_samples) < MIN_PERSONAL_PACK_SAMPLES:
            raise ValueError(
                f"Provide at least {MIN_PERSONAL_PACK_SAMPLES} sample posts separated by '---' to extract a Personal Dialect Pack (got {len(clean_samples)})."
            )
        clean_samples = clean_samples[:MAX_PERSONAL_PACK_SAMPLES]

        resolved_id = (
            validate_pack_id(pack_id)
            if pack_id and pack_id.strip()
            else slugify_pack_id(clean_name, prefix="personal_")
        )

        det_dialect, det_warmth, diag = detect_dialect_and_warmth(clean_samples)
        det_glossary = extract_code_switching_glossary(clean_samples)
        eng_targets = [e.target for e in det_glossary]

        dialect = det_dialect
        warmth = det_warmth
        description = (
            f"Personal dialect pack extracted from {len(clean_samples)} real sample posts "
            f"(dialect={det_dialect}, warmth={det_warmth})."
        )
        style_rules = _build_heuristic_style_rules(
            clean_samples, det_dialect, det_warmth, eng_targets
        )
        code_switching_policy = (
            f"Preserve the author's recurring English/brand terms verbatim ({', '.join(eng_targets[:8])}) "
            "while keeping everyday wording in the author's natural Arabic voice."
            if eng_targets
            else "Keep the author's natural Arabic phrasing consistent and avoid awkward literal translations."
        )
        llm_glossary: List[GlossaryEntry] = []
        reconstructed_inputs: List[str] = []
        warnings: List[str] = []
        used_ai_ok = False

        if use_ai:
            numbered = "\n\n---\n\n".join(
                f"[Sample #{i + 1}]\n{post}" for i, post in enumerate(clean_samples)
            )
            try:
                pred = self.extractor(
                    pack_name=clean_name,
                    sample_posts=numbered,
                    detected_dialect_hint=f"dialect={det_dialect}, warmth={det_warmth}, domain={diag['domain']}",
                    detected_english_terms=", ".join(eng_targets) or "None",
                )
                self.last_usage = extract_prediction_usage(pred)
                used_ai_ok = True

                raw_dialect = str(getattr(pred, "dialect", "") or "").strip()
                if raw_dialect in ARABIC_DIALECT_PRESETS:
                    dialect = raw_dialect

                raw_warmth = str(getattr(pred, "warmth_level", "") or "").strip()
                if raw_warmth in WARMTH_LEVEL_ORDER:
                    warmth = raw_warmth

                raw_desc = str(getattr(pred, "description", "") or "").strip()
                if len(raw_desc) >= 12:
                    description = raw_desc

                raw_rules = getattr(pred, "style_rules", None) or []
                parsed_rules = [str(r).strip() for r in raw_rules if str(r).strip()]
                if len(parsed_rules) >= 2:
                    style_rules = parsed_rules[:6]

                raw_cs = str(getattr(pred, "code_switching_policy", "") or "").strip()
                if len(raw_cs) >= 12:
                    code_switching_policy = raw_cs

                llm_glossary = _parse_llm_glossary_lines(
                    getattr(pred, "glossary_items", None) or []
                )
                raw_inputs = getattr(pred, "reconstructed_inputs", None) or []
                reconstructed_inputs = [
                    str(x).strip() for x in raw_inputs if str(x).strip()
                ]
            except Exception as exc:
                warnings.append(
                    f"AI enrichment fell back to deterministic extractor: {exc}"
                )

        # Merge deterministic + AI glossary (AI entries override same source if present)
        merged_glossary = merge_glossary_entries(
            pack_entries=det_glossary,
            workspace_entries=llm_glossary,
        )

        # Anchor platform shifts & drift rules on closest bundled pack for rock-solid defaults
        ref_pack = _reference_pack_for_dialect(dialect, str(diag["domain"]))
        platform_shifts = (
            dict(ref_pack.platform_register_shifts)
            if ref_pack is not None
            else {}
        )
        if ref_pack is not None:
            drift_rules = ref_pack.drift_rules.model_copy(
                update={"enable_ngram_signal": dialect == "egyptian_colloquial"}
            )
        else:
            drift_rules = DriftRulesConfig(
                anti_bot_patterns=list(DEFAULT_ANTI_BOT_PATTERNS),
                enable_ngram_signal=(dialect == "egyptian_colloquial"),
            )

        seed_corpus: List[SeedCorpusPair] = []
        for idx, sample_post in enumerate(clean_samples):
            in_note = (
                reconstructed_inputs[idx]
                if idx < len(reconstructed_inputs) and reconstructed_inputs[idx]
                else _fallback_input_note(sample_post, idx)
            )
            seed_corpus.append(
                SeedCorpusPair(
                    input_text=in_note,
                    output_text=sample_post,
                    platform_id=default_platform_id,
                    tags=["personal", dialect],
                )
            )

        pack = RegisterPack(
            id=resolved_id,
            name=clean_name,
            dialect=dialect,
            domain=str(diag["domain"]),
            warmth_level=warmth,  # type: ignore[arg-type]
            description=description,
            style_rules=style_rules,
            platform_register_shifts=platform_shifts,
            code_switching_policy=code_switching_policy,
            seed_corpus=seed_corpus,
            glossary=merged_glossary,
            drift_rules=drift_rules,
        )
        meta = {
            "used_ai": used_ai_ok,
            "detected_dialect": dialect,
            "detected_warmth": warmth,
            "samples_count": len(clean_samples),
            "warnings": warnings,
            "is_colloquial": is_colloquial_dialect(dialect),
        }
        return pack, meta


def extract_personal_pack(
    *,
    pack_name: str,
    samples_or_raw_text: Any,
    pack_id: Optional[str] = None,
    default_platform_id: Optional[str] = None,
    use_ai: bool = False,
    lm: Optional[dspy.LM] = None,
    adapter: Optional[Any] = None,
    extractor_module: Optional[PersonalDialectExtractorModule] = None,
) -> Tuple[RegisterPack, Dict[str, Any], TokenUsage]:
    """
    Pure Personal Dialect Pack extraction (zero disk writes):
    parse 3–10 samples and extract a validated `RegisterPack` plus metadata and token usage.
    """
    if isinstance(samples_or_raw_text, str):
        samples = parse_sample_posts(samples_or_raw_text)
    else:
        samples = _normalize_sample_list(list(samples_or_raw_text or []))

    mod = extractor_module or PersonalDialectExtractorModule()
    usage = TokenUsage()
    if use_ai and lm is not None:
        snap = snapshot_lm_history(lm)
        ctx_kwargs: Dict[str, Any] = {"lm": lm, "track_usage": True}
        if adapter is not None:
            ctx_kwargs["adapter"] = adapter
        with dspy.context(**ctx_kwargs):
            pack, meta = mod(
                pack_name=pack_name,
                samples=samples,
                pack_id=pack_id,
                default_platform_id=default_platform_id,
                use_ai=True,
            )
        usage = collect_lm_history_usage(snap, lm, fallback_usage=mod.last_usage)
    else:
        pack, meta = mod(
            pack_name=pack_name,
            samples=samples,
            pack_id=pack_id,
            default_platform_id=default_platform_id,
            use_ai=use_ai,
        )
        usage = mod.last_usage

    return pack, meta, usage


def extract_and_save_personal_pack(
    *,
    pack_name: str,
    samples_or_raw_text: Any,
    pack_id: Optional[str] = None,
    default_platform_id: Optional[str] = None,
    use_ai: bool = False,
    lm: Optional[dspy.LM] = None,
    adapter: Optional[Any] = None,
    custom_dir: Optional[str] = None,
    extractor_module: Optional[PersonalDialectExtractorModule] = None,
) -> PersonalPackExtractionResult:
    """
    High-level compatibility entry point: extract a Personal Dialect Pack and persist it to disk.
    """
    pack, meta, usage = extract_personal_pack(
        pack_name=pack_name,
        samples_or_raw_text=samples_or_raw_text,
        pack_id=pack_id,
        default_platform_id=default_platform_id,
        use_ai=use_ai,
        lm=lm,
        adapter=adapter,
        extractor_module=extractor_module,
    )
    saved_path = save_custom_register_pack(pack, custom_dir=custom_dir)
    return PersonalPackExtractionResult(
        pack=pack,
        saved_path=str(saved_path),
        samples_count=int(meta["samples_count"]),
        used_ai=bool(meta["used_ai"]),
        detected_dialect=str(meta["detected_dialect"]),
        detected_warmth=str(meta["detected_warmth"]),
        warnings=list(meta["warnings"]),
        usage=usage,
    )
