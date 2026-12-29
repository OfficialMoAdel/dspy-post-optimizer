"""
Hybrid Anti-Bot & Formal-Drift Gate (Phase 4.4 / v12 — pure Python, $0, zero scikit-learn).

Two-layer design acting as a calm "Anti-Bot & Formal-Drift Radar" rather than a slang enforcer:
1. Deterministic pattern layer:
   - Structural Anti-Bot templates (e.g. 'ليس مجرد ... بل هو', 'يعد ... بمثابة', 'في عالم اليوم المتسارع')
     matched diacritic-tolerantly with bounded wildcards -> blocking drift error + 1-line repair hint.
   - Formal-Drift markers (e.g. 'من أجل', 'علاوة على ذلك', 'حيث أن', repeated 'الذي/التي')
     active when using Egyptian colloquial Register Packs -> triggers repair only at >= threshold
     (default 2) so a single accidental marker never breaks a crisp X post.
   - Soft balance warnings for over-colloquial cartoon slang or awkward non-tech Anglicisms.
2. Supporting statistical Character 4-gram signal (Lidstone smoothing gamma=0.1):
   - Inspired by `gr33ndata/targem.dialect`, zero external dependencies or downloaded datasets.
   - Activates ONLY when Arabic character length >= `min_arabic_chars_for_ngram` (default 120),
     preventing false positives on short mixed EN/AR X tweets.
"""

import functools
import hashlib
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from post_optimizer.models import DriftReport, DriftRulesConfig, RegisterPack

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HANDLE_RE = re.compile(r"@[A-Za-z0-9_]+")
_ARABIC_DIACRITICS_TATWEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ALEF_RE = re.compile(r"[أإآٱ]")
_NON_ARABIC_RE = re.compile(r"[^\u0621-\u064A\s]+")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")
_WHITESPACE_RE = re.compile(r"\s+")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")
_DIAC_OPT = r"[\u064B-\u065F\u0670\u0640]*"

DEFAULT_ANTI_BOT_PATTERNS: Tuple[str, ...] = (
    "في عالم اليوم المتسارع",
    "في عصرنا الحالي",
    "في ظل التطور التكنولوجي",
    "هل تساءلت يوما",
    "دعنا نستكشف",
    "ليس مجرد .* بل هو",
    "لا يقتصر الأمر على .* بل",
    "يعد .* بمثابة",
    "تعد .* بمثابة",
    "يمثل نقلة نوعية",
    "إطلاق العنان",
    "ثورة حقيقية في عالم",
    "تجربة لا تنسى",
    "استثنائية بكل المقاييس",
    "وفي الختام",
    "ختاما يمكن القول",
    "لا تتردد في",
    "شاركنا رأيك في التعليقات أدناه",
)

# Colloquial dialects where deterministic `formal_drift_markers` & repeated الذي/التي apply
COLLOQUIAL_DIALECTS = frozenset(
    {
        "egyptian_colloquial",
        "gulf_colloquial",
        "levantine_colloquial",
    }
)

_DIALECT_DISPLAY_LABELS: Dict[str, str] = {
    "egyptian_colloquial": "natural educated Egyptian Arabic",
    "gulf_colloquial": "natural Gulf Arabic",
    "levantine_colloquial": "natural Levantine Arabic",
}


def is_colloquial_dialect(dialect: Optional[str]) -> bool:
    """True for Egyptian, Gulf, Levantine, or any custom `*_colloquial` dialect."""
    clean = (dialect or "").strip().lower()
    return bool(clean and (clean in COLLOQUIAL_DIALECTS or clean.endswith("_colloquial")))


def _dialect_display_label(dialect: str) -> str:
    return _DIALECT_DISPLAY_LABELS.get(dialect, "natural colloquial Arabic")


# Repeated stiff MSA relative pronouns (with optional Arabic proclitics و/ف/ب/ل)
MSA_RELATIVE_RE = re.compile(
    rf"(?<![\u0621-\u064A])(?:[وفب]?ال{_DIAC_OPT}(?:ذ{_DIAC_OPT}ي|ت{_DIAC_OPT}ي)|لل{_DIAC_OPT}(?:ذ{_DIAC_OPT}ي|ت{_DIAC_OPT}ي))(?![\u0621-\u064A])"
)
_MSA_RELATIVE_RE = MSA_RELATIVE_RE

# Compact built-in reference snippets for the pure-Python Character 4-gram dialect model.
_BUILTIN_EGYPTIAN_SNIPPETS: Tuple[str, ...] = (
    "أغلب المشاريع الصغيرة بتضيع وقتها في تعقيد البنية قبل ما ييجي أول مية مستخدم واللي فرق معانا فعلاً إننا بدأنا بالحل الأبسط",
    "لو الشغل مربوط مباشرة بالواجهة فأنت فعلياً كاتب نسخة واحدة مش هينفع تتوسع بسهولة لكن فصل الطبقات بينقذك قدام",
    "قبل ما تزوّد حاجة فوق المشكلة افتح السجلات الأول وشوف السبب الحقيقي عشان أغلب مشاكل البطء بتتحل بتعديل بسيط",
    "اللي بيضايق أي حد بيطلب أونلاين مش السعر هي إنه يبعت رسالة ويفضل مستني يومين حد يرد عليه وبعدها الشحنة تتأخر",
    "عشان كده في شغلنا بنمشي بقاعدة بسيطة بنأكد طلبك خلال ساعة وبتوصلك رسالة واضحة بميعاد التوصيل بالضبط",
    "قبل ما ننزل أي قطعة جديدة بنغسل العينة خمس مرات ولو كشّت أو لونها بهت بنرجعها ومش بتطلع للعميل أصلاً",
    "لو عايز تحجز حصتك للأسبوع ده ابعتلنا على الرسايل دلوقتي وهنرشحلك الأنسب لميزانيتك بصراحة من غير حشو",
    "كتير بيسألونا أبدأ بالخطة الأساسية ولا أستنى شوية إحنا شايفين إن البداية السريعة بتوفر عليك تعديلات كتير بعدين",
    "المراجعة بتاخد عشر دقايق لما تقسّم الشغل لحاجات صغيرة واضحة بدل ما تبعت ملف كبير محدش بيقرأه بتركيز",
    "الفكرة مش إنك تستخدم أدوات كتير الفكرة إنك تختار اللي يشيل حملك الحالي من غير صداع صيانة كل يوم",
    "ممكن تلاقي الحل في سطر واحد لما تفهم اللي بيحصل جوه الكود بدل ما تخمّن وتضيّع يومك كله",
    "إحنا بنشتغل بهدوء وبنشارك اللي جرّبناه فعلاً عشان لو حد واقع في نفس المشكلة يوفر على نفسه الوقت والمجهود",
    "خليك واضح مع الناس قولهم السعر كام والتوصيل إمتى والنتيجة اللي هياخدوها من غير كلام إنشائي ملوش لازمة",
    "الذكاء الاصطناعي كويس في الصياغة بس التحقق البرمجي هو اللي بيخليك تنام مطمّن إن النتيجة طالعة مظبوطة",
)

_BUILTIN_FORMAL_MSA_SNIPPETS: Tuple[str, ...] = (
    "يعد هذا النهج بمثابة خطوة أساسية من أجل تحقيق الكفاءة التشغيلية وتعزيز الأداء العام للمؤسسة بشكل ملحوظ",
    "في عالم اليوم المتسارع ينبغي على الشركات أن تواكب التطورات التقنية الحديثة لضمان استمرارية نموها ونجاحها",
    "علاوة على ذلك فإن الاعتماد على الحلول المبتكرة يؤدي إلى تحسين جودة الخدمات التي تقدم للمستخدمين النهائيين",
    "حيث أن البيانات تشير بوضوح إلى أهمية التخطيط المسبق فإننا سوف نقوم بتنفيذ هذه المرحلة خلال الربع القادم",
    "تجدر الإشارة إلى أن التحديات التي تواجه الفرق الهندسية تتطلب منهجية شاملة توازن بين السرعة والدقة",
    "وعلى الرغم من الصعوبات الأولية إلا أن النتائج المحققة تؤكد نجاح الاستراتيجية التي تم اعتمادها مؤخراً",
    "لقد تم تصميم هذه المنظومة بعناية فائقة لتلبية كافة احتياجات العملاء الذين يبحثون عن الجودة والموثوقية",
    "وبالتالي فإن الاستثمار في البنية التحتية السليمة يمثل ركيزة جوهرية لا يمكن الاستغناء عنها في العصر الحالي",
    "من أجل الحصول على أفضل النتائج الممكنة يرجى مراجعة الإرشادات المرفقة والتأكد من استيفاء جميع المتطلبات",
    "إن التميز في تقديم المحتوى الاحترافي لا يقتصر على استخدام المصطلحات الدقيقة بل يشمل وضوح الرسالة وتسلسل الأفكار",
    "تتيح هذه الأداة المتقدمة للمطورين إمكانية إدارة المشاريع المعقدة بسهولة ويسر مما يسهم في رفع الإنتاجية",
    "وفي الختام يمكن القول إن الالتزام بالمعايير المهنية العالية يعد الضمان الحقيقي لكسب ثقة الجمهور المستهدف",
    "نظراً لأهمية هذا الموضوع فقد حرصنا على إعداد دليل متكامل يوضح الخطوات الأساسية التي ينبغي اتباعها",
    "يسعى الفريق إلى تطوير حلول متكاملة تواكب تطلعات السوق وتوفر تجربة استخدام متميزة لمختلف شرائح المجتمع",
    "يعتمد أداء الواجهة البرمجية على جودة الفهارس داخل قاعدة البيانات وتقليل الاستعلامات المتكررة عبر الخادم",
    "يوفر هذا التحديث آلية واضحة لفصل منطق الأعمال عن طبقة العرض مما يسهل صيانة الشيفرة واختبارها تلقائياً",
    "يتم تأكيد الطلبات الواردة خلال ساعة عمل واحدة مع إرسال إشعار محدد بموعد الشحن المتوقع إلى عنوان العميل",
    "يُفضل تقسيم التغييرات البرمجية إلى دفعات صغيرة ومحددة ليسهل على أعضاء الفريق مراجعتها قبل الدمج النهائي",
    "تساعد مقارنة الباقات بوضوح على تحديد الخيار الأنسب لمرحلة المشروع الحالية وميزانية التشغيل المتاحة",
)


def normalize_arabic_for_dialect(text: str) -> str:
    """
    Normalize Arabic text following the targem.dialect pipeline:
    remove URLs & @handles, strip diacritics/tatweel, unify alef variants, replace
    non-Arabic characters with spaces, collapse 3+ repeated chars to 2, collapse whitespace.
    """
    if not text:
        return ""
    cleaned = _URL_RE.sub(" ", text)
    cleaned = _HANDLE_RE.sub(" ", cleaned)
    cleaned = _ARABIC_DIACRITICS_TATWEEL_RE.sub("", cleaned)
    cleaned = _ALEF_RE.sub("ا", cleaned)
    cleaned = _NON_ARABIC_RE.sub(" ", cleaned)
    cleaned = _REPEATED_CHAR_RE.sub(r"\1\1", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def count_arabic_letters(text: str) -> int:
    """Count pure Arabic alphabetic letters (excluding Latin tech tokens, digits, punctuation)."""
    if not text:
        return 0
    normalized = _ARABIC_DIACRITICS_TATWEEL_RE.sub("", text)
    return len(_ARABIC_LETTER_RE.findall(normalized))


@functools.lru_cache(maxsize=512)
def compile_arabic_tolerant_pattern(raw_pattern: str) -> re.Pattern[str]:
    """
    Compile a pattern string with:
    - Bounded wildcard support: `.*` becomes `[^\\n]{1,60}?` so it never spans whole posts.
    - Attached trailing Arabic preposition marker (`ب` / `بـ`, e.g. `سوف نقوم بـ`) matching
      verbs directly attached to it (`سوف نقوم بتنفيذ`, `سوف نقوم بتطوير`).
    - Attached leading Arabic proclitics (`و`, `ف`, `ب`, `ل`) without double-matching.
    - Diacritic & tatweel tolerance between Arabic letters.
    - Equivalence classes for Alef (ا/أ/إ/آ/ٱ), Yeh (ي/ى), and Teh Marbuta (ه/ة).
    - ASCII word boundaries when starting/ending on Latin word chars.
    """
    pattern_in = (raw_pattern or "").strip()
    if not pattern_in:
        return re.compile(r"(?!)")

    has_attached_trailing_ba = bool(
        re.search(r"\s+ب\u0640?$", pattern_in)
    )
    pattern_core = re.sub(r"\u0640+$", "", pattern_in).strip()
    if not pattern_core:
        return re.compile(r"(?!)")

    # Split on intentional .* wildcard tokens (keep literal text escaped)
    segments = re.split(r"\s*\.\*\s*", pattern_core)
    compiled_segments: List[str] = []
    for seg_idx, seg in enumerate(segments):
        if not seg:
            continue
        pieces: List[str] = []
        seg_start = 0
        # Handle leading Arabic definite article `ال` (e.g. `الـ performance`) so it also matches `للـ performance`
        if seg_idx == 0 and len(seg) >= 2 and seg[0] in "اأإآٱ" and seg[1] == "ل":
            pieces.append(rf"(?:[وفب]?[اأإآٱ]{_DIAC_OPT}ل|ل{_DIAC_OPT}ل){_DIAC_OPT}")
            seg_start = 2

        for idx in range(seg_start, len(seg)):
            ch = seg[idx]
            if ch in "اأإآٱ":
                pieces.append("[اأإآٱ]")
            elif ch in "يى":
                pieces.append("[يى]")
            elif ch in "هة":
                pieces.append("[هة]")
            elif ch.isspace():
                pieces.append(r"\s+")
                continue
            elif _ARABIC_DIACRITICS_TATWEEL_RE.match(ch):
                continue
            else:
                pieces.append(re.escape(ch))

            if _ARABIC_LETTER_RE.match(ch) and idx < len(seg) - 1:
                pieces.append(_DIAC_OPT)
        # Allow trailing diacritics/shadda on final Arabic letter (even if pattern ended with a diacritic)
        seg_stripped = _ARABIC_DIACRITICS_TATWEEL_RE.sub("", seg)
        if seg_stripped and _ARABIC_LETTER_RE.match(seg_stripped[-1]):
            if not pieces or pieces[-1] != _DIAC_OPT:
                pieces.append(_DIAC_OPT)
        compiled_segments.append("".join(pieces))

    body = r"\s*[^\n]{1,60}?\s*".join(compiled_segments)
    stripped_core = _ARABIC_DIACRITICS_TATWEEL_RE.sub("", pattern_core).strip()
    if not stripped_core:
        return re.compile(r"(?!)")
    first_ch = stripped_core[0]
    last_ch = stripped_core[-1]
    has_leading_al = len(stripped_core) >= 2 and stripped_core[0] in "اأإآٱ" and stripped_core[1] == "ل"
    if re.match(r"[A-Za-z0-9_]", first_ch):
        prefix = r"(?<![A-Za-z0-9_])"
    elif has_leading_al:
        prefix = r"(?<![\u0621-\u064A])"
    elif _ARABIC_LETTER_RE.match(first_ch):
        if first_ch in ("و", "ف"):
            prefix = r"(?<![\u0621-\u064A])"
        elif first_ch in ("ب", "ل"):
            prefix = r"(?<![\u0621-\u064A])[وف]?"
        else:
            prefix = r"(?<![\u0621-\u064A])[وفبل]?"
    else:
        prefix = ""

    if has_attached_trailing_ba:
        suffix = r"[\u0621-\u064A]+"
    elif re.match(r"[A-Za-z0-9_]", last_ch):
        suffix = r"(?![A-Za-z0-9_])"
    elif _ARABIC_LETTER_RE.match(last_ch):
        suffix = r"(?![\u0621-\u064A])"
    else:
        suffix = ""
    return re.compile(f"{prefix}{body}{suffix}", re.IGNORECASE)


_compile_arabic_tolerant_pattern = compile_arabic_tolerant_pattern


class CharNgramDialectClassifier:
    """
    Lightweight pure-Python Character 4-gram dialect scorer with Lidstone smoothing (gamma=0.1).
    Distinguishes `egyptian` cadence from `formal` MSA cadence as a supporting signal.
    """

    def __init__(
        self,
        egyptian_texts: Sequence[str],
        formal_texts: Sequence[str],
        order: int = 4,
        gamma: float = 0.1,
    ) -> None:
        self.order = max(2, int(order))
        self.gamma = float(gamma)
        self._ctx_len = self.order - 1
        self._egy_grams: Counter[str] = Counter()
        self._egy_ctx: Counter[str] = Counter()
        self._msa_grams: Counter[str] = Counter()
        self._msa_ctx: Counter[str] = Counter()
        alphabet: set[str] = set()

        for text in egyptian_texts:
            self._add_text(text, self._egy_grams, self._egy_ctx, alphabet)
        for text in formal_texts:
            self._add_text(text, self._msa_grams, self._msa_ctx, alphabet)

        # Conditional Lidstone smoothing P(c | ctx) normalizes over next-character alphabet size |Σ|
        self._vocab_size = max(1, len(alphabet))

    def _add_text(
        self,
        text: str,
        gram_counts: Counter[str],
        ctx_counts: Counter[str],
        alphabet: set[str],
    ) -> None:
        norm = normalize_arabic_for_dialect(text)
        if not norm:
            return
        padded = (" " * self._ctx_len) + norm + " "
        for i in range(len(padded) - self.order + 1):
            gram = padded[i : i + self.order]
            ctx = gram[:-1]
            gram_counts[gram] += 1
            ctx_counts[ctx] += 1
            alphabet.add(gram[-1])

    def _avg_log_prob(
        self,
        padded: str,
        gram_counts: Counter[str],
        ctx_counts: Counter[str],
    ) -> float:
        total_steps = len(padded) - self.order + 1
        if total_steps <= 0:
            return 0.0
        gv = self.gamma * self._vocab_size
        total_ll = 0.0
        for i in range(total_steps):
            gram = padded[i : i + self.order]
            ctx = gram[:-1]
            prob = (gram_counts.get(gram, 0) + self.gamma) / (
                ctx_counts.get(ctx, 0) + gv
            )
            total_ll += math.log(prob)
        return total_ll / total_steps

    def score(self, text: str) -> Tuple[float, float]:
        """Return `(egyptian_prob, margin)` where margin = egy_ll - msa_ll."""
        norm = normalize_arabic_for_dialect(text)
        if not norm:
            return 0.5, 0.0
        padded = (" " * self._ctx_len) + norm + " "
        egy_ll = self._avg_log_prob(padded, self._egy_grams, self._egy_ctx)
        msa_ll = self._avg_log_prob(padded, self._msa_grams, self._msa_ctx)
        margin = egy_ll - msa_ll
        clamped = max(-20.0, min(20.0, margin * 10.0))
        prob = 1.0 / (1.0 + math.exp(-clamped))
        return round(prob, 4), round(margin, 4)


_DEFAULT_CLASSIFIER = CharNgramDialectClassifier(
    egyptian_texts=_BUILTIN_EGYPTIAN_SNIPPETS,
    formal_texts=_BUILTIN_FORMAL_MSA_SNIPPETS,
)
_PACK_CLASSIFIER_CACHE: Dict[str, Tuple[str, CharNgramDialectClassifier]] = {}


def _get_classifier_for_pack(
    register_pack: Optional[RegisterPack] = None,
) -> CharNgramDialectClassifier:
    if register_pack is None or not register_pack.seed_corpus:
        return _DEFAULT_CLASSIFIER
    if register_pack.dialect != "egyptian_colloquial":
        return _DEFAULT_CLASSIFIER
    extra_egy = [p.output_text.strip() for p in register_pack.seed_corpus if p.output_text.strip()]
    if not extra_egy:
        return _DEFAULT_CLASSIFIER
    corpus_digest = hashlib.sha1("\x00".join(extra_egy).encode("utf-8")).hexdigest()[:16]
    cached = _PACK_CLASSIFIER_CACHE.get(register_pack.id)
    if cached is not None and cached[0] == corpus_digest:
        return cached[1]
    clf = CharNgramDialectClassifier(
        egyptian_texts=list(_BUILTIN_EGYPTIAN_SNIPPETS) + extra_egy,
        formal_texts=_BUILTIN_FORMAL_MSA_SNIPPETS,
    )
    _PACK_CLASSIFIER_CACHE[register_pack.id] = (corpus_digest, clf)
    return clf


def _scan_drift_details(
    text: str,
    drift_rules: Optional[DriftRulesConfig] = None,
    check_formal_markers: bool = True,
) -> Tuple[List[str], List[str], int]:
    """
    Scan text and return `(anti_bot_spans, formal_spans_dedup, formal_hit_count)`.
    `formal_hit_count` counts repeated MSA relative pronoun occurrences (الذي/التي >= 2)
    even when the exact same pronoun repeats (e.g. 'الذي ... الذي' -> count 2).
    """
    if not text:
        return [], [], 0

    anti_bot_pats = (
        list(drift_rules.anti_bot_patterns)
        if drift_rules and drift_rules.anti_bot_patterns
        else list(DEFAULT_ANTI_BOT_PATTERNS)
    )
    bot_spans: List[str] = []
    seen_bot: set[str] = set()
    for pat in anti_bot_pats:
        for m in _compile_arabic_tolerant_pattern(pat).finditer(text):
            seg = m.group(0).strip()
            key = seg.lower()
            if seg and key not in seen_bot:
                seen_bot.add(key)
                bot_spans.append(seg)

    formal_spans: List[str] = []
    seen_formal: set[str] = set()
    formal_hit_count = 0
    if check_formal_markers and drift_rules and drift_rules.formal_drift_markers:
        for marker in drift_rules.formal_drift_markers:
            for m in _compile_arabic_tolerant_pattern(marker).finditer(text):
                seg = m.group(0).strip()
                key = seg.lower()
                if seg and key not in seen_formal:
                    seen_formal.add(key)
                    formal_spans.append(seg)
                    formal_hit_count += 1
        # Flag repeated stiff relative pronouns (الذي/التي) when >= 2 occurrences (counting duplicates!)
        rel_hits = [m.group(0).strip() for m in _MSA_RELATIVE_RE.finditer(text)]
        if len(rel_hits) >= 2:
            formal_hit_count += len(rel_hits)
            for seg in rel_hits:
                key = seg.lower()
                if key not in seen_formal:
                    seen_formal.add(key)
                    formal_spans.append(seg)

    return bot_spans, formal_spans, formal_hit_count


def find_drift_spans(
    text: str,
    drift_rules: Optional[DriftRulesConfig] = None,
    check_formal_markers: bool = True,
) -> Tuple[List[str], List[str]]:
    """
    Return `(anti_bot_spans, formal_drift_spans)` as exact substrings found inside `text`
    for UI visual highlighting and reporting.
    """
    bot_spans, formal_spans, _ = _scan_drift_details(
        text,
        drift_rules=drift_rules,
        check_formal_markers=check_formal_markers,
    )
    return bot_spans, formal_spans


def evaluate_drift(
    text: str,
    register_pack: Optional[RegisterPack] = None,
    drift_rules: Optional[DriftRulesConfig] = None,
    dialect: Optional[str] = None,
    enable_ngram_override: Optional[bool] = None,
    warmth_level: Optional[str] = None,
    language: Optional[str] = None,
) -> DriftReport:
    """
    Run the two-layer zero-cost Hybrid Anti-Bot & Formal-Drift Gate on `text`.
    - When `language == "en"`, Arabic drift rules are skipped cleanly.
    - When `register_pack` is supplied, uses its `drift_rules`, `dialect`, and `seed_corpus`.
    - When `warmth_level` is tuned (e.g. `formal_calm` or `white_arabic`), reconciles
      `effective_dialect` via `resolve_effective_dialect` so formal output requested by
      the user is never rejected as formal MSA drift.
    - Anti-bot structural patterns ALWAYS trigger an error + surgical repair hint.
    - Formal-drift markers trigger errors only when count >= `formal_drift_threshold`
      (and only for colloquial dialects), preventing false positives on short tweets.
    - Character 4-gram scoring activates ONLY when `arabic_char_count >= min_arabic_chars_for_ngram`.
    """
    raw = (text or "").strip()
    if not raw:
        return DriftReport(is_clean=True)

    arabic_chars = count_arabic_letters(raw)
    if (language or "").strip().lower() == "en":
        return DriftReport(is_clean=True, arabic_char_count=arabic_chars)

    rules = drift_rules or (
        register_pack.drift_rules
        if register_pack is not None
        else DriftRulesConfig(anti_bot_patterns=list(DEFAULT_ANTI_BOT_PATTERNS))
    )
    if dialect and dialect.strip():
        effective_dialect = dialect.strip()
    elif warmth_level and warmth_level.strip():
        from post_optimizer.platforms import resolve_effective_dialect

        effective_dialect = resolve_effective_dialect(
            arabic_dialect=register_pack.dialect if register_pack is not None else "",
            register_pack=register_pack,
            warmth_level=warmth_level,
        )
    else:
        effective_dialect = (
            register_pack.dialect if register_pack is not None else ""
        ).strip()
    is_colloquial = is_colloquial_dialect(effective_dialect)
    is_egyptian = effective_dialect == "egyptian_colloquial"
    dialect_label = _dialect_display_label(effective_dialect)

    bot_matches, formal_matches, formal_hit_count = _scan_drift_details(
        raw,
        drift_rules=rules,
        check_formal_markers=is_colloquial,
    )

    over_colloquial: List[str] = []
    seen_over: set[str] = set()
    if rules.over_colloquial_markers:
        for marker in rules.over_colloquial_markers:
            for m in _compile_arabic_tolerant_pattern(marker).finditer(raw):
                seg = m.group(0).strip()
                if seg and seg.lower() not in seen_over:
                    seen_over.add(seg.lower())
                    over_colloquial.append(seg)

    anglicisms: List[str] = []
    seen_ang: set[str] = set()
    if rules.anglicism_warnings:
        for marker in rules.anglicism_warnings:
            for m in _compile_arabic_tolerant_pattern(marker).finditer(raw):
                seg = m.group(0).strip()
                if seg and seg.lower() not in seen_ang:
                    seen_ang.add(seg.lower())
                    anglicisms.append(seg)

    errors: List[str] = []
    warnings: List[str] = []

    if bot_matches:
        errors.append(
            f"Anti-bot template(s) detected: {', '.join(bot_matches[:4])}; rewrite in direct human phrasing."
        )

    threshold = max(1, int(rules.formal_drift_threshold or 2))
    formal_error_triggered = False
    if is_colloquial and formal_hit_count > 0:
        if formal_hit_count >= threshold:
            formal_error_triggered = True
            errors.append(
                f"Formal MSA drift detected ({formal_hit_count} hits: {', '.join(formal_matches[:4])}); shift back to {dialect_label}."
            )
        else:
            warnings.append(
                f"Minor formal marker noticed ({formal_matches[0]}); consider warmer phrasing in {dialect_label}."
            )

    if over_colloquial:
        warnings.append(
            f"Over-colloquial / pushy hype phrasing detected ({', '.join(over_colloquial[:3])}); keep tone calm and credible."
        )
    if anglicisms:
        warnings.append(
            f"Awkward non-tech Anglicism detected ({', '.join(anglicisms[:3])}); keep everyday words in natural Arabic."
        )

    ngram_enabled = (
        enable_ngram_override
        if enable_ngram_override is not None
        else rules.enable_ngram_signal
    )
    ngram_applied = False
    egy_prob: Optional[float] = None
    ngram_margin: Optional[float] = None

    if (
        ngram_enabled
        and is_egyptian
        and arabic_chars >= int(rules.min_arabic_chars_for_ngram or 120)
    ):
        clf = _get_classifier_for_pack(register_pack)
        egy_prob, ngram_margin = clf.score(raw)
        ngram_applied = True
        if egy_prob < 0.20 or (formal_matches and egy_prob < 0.35):
            formal_error_triggered = True
            errors.append(
                f"Statistical dialect drift: text reads heavily formal/MSA (egyptian_score={egy_prob:.2f}); rewrite smoothly in educated Egyptian Arabic without forced slang."
            )
        elif egy_prob < 0.45:
            warnings.append(
                f"Mild formal cadence noticed (egyptian_score={egy_prob:.2f}); soften stiff MSA transitions."
            )

    repair_parts: List[str] = []
    if bot_matches:
        repair_parts.append(f"remove robotic phrasing ({', '.join(bot_matches[:3])})")
    if formal_error_triggered and is_colloquial:
        hint_markers = (
            f" ({', '.join(formal_matches[:3])})" if formal_matches else ""
        )
        repair_parts.append(
            f"replace stiff MSA transitions{hint_markers} with {dialect_label} while keeping English brand/technical terms untouched"
        )
    repair_hint = (
        "Drift Repair: " + "; ".join(repair_parts) + "."
        if repair_parts
        else ""
    )

    highlighted: List[str] = []
    seen_hl: set[str] = set()
    for span in bot_matches + formal_matches + over_colloquial + anglicisms:
        key = span.lower()
        if span and key not in seen_hl:
            seen_hl.add(key)
            highlighted.append(span)

    return DriftReport(
        is_clean=len(errors) == 0,
        anti_bot_matches=bot_matches,
        formal_drift_matches=formal_matches,
        formal_drift_count=formal_hit_count,
        over_colloquial_matches=over_colloquial,
        anglicism_matches=anglicisms,
        arabic_char_count=arabic_chars,
        ngram_applied=ngram_applied,
        egyptian_prob=egy_prob,
        ngram_margin=ngram_margin,
        errors=errors,
        warnings=warnings,
        repair_hint=repair_hint,
        highlighted_spans=highlighted,
    )
