"""
Pure Python Voice Learning Engine (Phase 2.3 / v10 — zero Streamlit dependency):
- Extracts real human-edited / high-engagement winner pairs `(input_text, human_final_output)`
- Dynamic Few-Shot Winner Retrieval (bilingual EN/AR similarity + quality weighting, $0 compile cost)
- Deterministic Voice & Cadence Alignment scorer
- Auto-Voice Nudge detector (triggers calm refresh prompt at 5+ new real winners)
- Holdout A/B Benchmark comparing Baseline vs Dynamic Few-Shot vs Fixed GEPA on quality-per-dollar
"""

import math
import re
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from post_optimizer.constants import (
    AUTO_VOICE_NUDGE_THRESHOLD,
    OUTCOME_TAG_HIGH,
    OUTCOME_TAG_WEAK,
)
from post_optimizer.core.glossary import (
    normalize_arabic_text,
    tokenize_bilingual,
)
from post_optimizer.helpers import (
    detect_ai_slop,
    is_rtl_text,
)
from post_optimizer.models import (
    OptimizationRecord,
    RegisterPack,
    VoiceABBenchmarkResult,
    VoiceNudgeStatus,
    VoiceProfileRecord,
    VoiceStrategyMetrics,
)

_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)


def _normalize_tokens(text: str) -> set[str]:
    return {tok for tok in tokenize_bilingual(text) if len(tok) >= 2}


def _char_trigrams(text: str) -> set[str]:
    cleaned = re.sub(r"\s+", " ", normalize_arabic_text((text or "").strip().lower()))
    if len(cleaned) < 3:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 3] for i in range(len(cleaned) - 2)}


def _tfidf_features(text: str) -> List[str]:
    """Extract normalized bilingual word tokens + Arabic-normalized char trigrams for TF-IDF."""
    words = [tok for tok in tokenize_bilingual(text) if len(tok) >= 2]
    cleaned = re.sub(r"\s+", " ", normalize_arabic_text((text or "").strip().lower()))
    trigrams = (
        [f"~{cleaned[i : i + 3]}" for i in range(len(cleaned) - 2)]
        if len(cleaned) >= 3
        else []
    )
    # Weight lexical tokens 2x over character trigrams so rare technical/domain words dominate
    return words + words + trigrams


def compute_tfidf_cosine_scores(
    query_text: str,
    documents: Sequence[str],
) -> List[float]:
    """
    Lightweight Pure-Python TF-IDF + Cosine Similarity (zero scikit-learn dependency).
    Fits smoothed IDF = log((1 + N) / (1 + df)) + 1 across `documents`, then returns
    cosine similarity in [0.0, 1.0] for each document against `query_text`.
    """
    n_docs = len(documents)
    if n_docs == 0:
        return []

    query_feats = _tfidf_features(query_text)
    if not query_feats:
        return [0.0] * n_docs

    doc_counters: List[Counter[str]] = [Counter(_tfidf_features(doc)) for doc in documents]
    df: Counter[str] = Counter()
    for cnt in doc_counters:
        for term in cnt:
            df[term] += 1

    def _idf(term: str) -> float:
        return math.log((1.0 + n_docs) / (1.0 + df.get(term, 0))) + 1.0

    q_counts = Counter(query_feats)
    q_vec: Dict[str, float] = {
        term: (1.0 + math.log(count)) * _idf(term)
        for term, count in q_counts.items()
    }
    q_norm = math.sqrt(sum(val * val for val in q_vec.values()))
    if q_norm <= 0.0:
        return [0.0] * n_docs

    scores: List[float] = []
    for cnt in doc_counters:
        if not cnt:
            scores.append(0.0)
            continue
        dot = 0.0
        d_norm_sq = 0.0
        for term, count in cnt.items():
            weight = (1.0 + math.log(count)) * _idf(term)
            d_norm_sq += weight * weight
            q_w = q_vec.get(term)
            if q_w is not None:
                dot += q_w * weight
        d_norm = math.sqrt(d_norm_sq)
        scores.append(dot / (q_norm * d_norm) if d_norm > 0.0 else 0.0)
    return scores


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _flatten_output(output: object) -> str:
    if isinstance(output, list):
        return "\n\n".join(str(x).strip() for x in output if str(x).strip())
    return str(output or "").strip()


def record_effective_output(rec: OptimizationRecord) -> str:
    """Return human_final_output when present, otherwise fall back to AI best_output."""
    if rec.human_final_output:
        flat = _flatten_output(rec.human_final_output)
        if flat:
            return flat
    return _flatten_output(rec.best_output)


def is_real_world_winner(rec: OptimizationRecord) -> bool:
    """True if run was manually refined by the user or tagged high engagement (and not weak)."""
    if rec.outcome_tag == OUTCOME_TAG_WEAK:
        return False
    has_human_edit = bool(
        rec.human_final_output
        and _flatten_output(rec.human_final_output) != _flatten_output(rec.best_output)
    )
    return has_human_edit or rec.outcome_tag == OUTCOME_TAG_HIGH


def extract_winner_pairs(
    history_records: Sequence[OptimizationRecord],
    platform_id: str,
    include_ai_winners: bool = True,
) -> List[Dict[str, object]]:
    """
    Extract clean training/retrieval pairs `(input_text, final_output)` for `platform_id`.
    Skips `weak` runs, prefers `human_final_output` over AI `best_output`, and sorts
    human-edited / high-engagement winners first.
    """
    pairs: List[Dict[str, object]] = []
    seen_inputs: set[str] = set()

    for rec in history_records:
        if rec.outcome_tag == OUTCOME_TAG_WEAK:
            continue
        rec_pid = rec.platform_id or (
            "x_thread" if rec.mode == "thread" else "x_single"
        )
        if rec_pid != platform_id:
            continue

        concept = (rec.input_text or "").strip()
        final_out = record_effective_output(rec)
        if not concept or not final_out:
            continue

        has_human = bool(
            rec.human_final_output
            and _flatten_output(rec.human_final_output) != _flatten_output(rec.best_output)
        )
        is_high = rec.outcome_tag == OUTCOME_TAG_HIGH

        if not include_ai_winners and not (has_human or is_high):
            continue

        dedup_key = f"{concept[:160].lower()}||{final_out[:160].lower()}"
        if dedup_key in seen_inputs:
            continue
        seen_inputs.add(dedup_key)

        pairs.append(
            {
                "input_text": concept,
                "output_text": final_out,
                "raw_output": rec.human_final_output or rec.best_output,
                "ai_output": rec.best_output,
                "is_human_edited": has_human,
                "is_high_engagement": is_high,
                "best_score": float(rec.best_score or 0.0),
                "timestamp": rec.timestamp,
            }
        )

    pairs.sort(
        key=lambda item: (
            1 if item["is_high_engagement"] else 0,
            1 if item["is_human_edited"] else 0,
            float(item["best_score"]),
        ),
        reverse=True,
    )
    return pairs


def retrieve_dynamic_few_shot_winners(
    query_text: str,
    history_records: Sequence[OptimizationRecord],
    platform_id: str,
    top_k: int = 3,
    format_as_pairs: bool = True,
    register_pack: Optional[RegisterPack] = None,
) -> List[str]:
    """
    Dynamic Few-Shot Winner Retrieval ($0 compile cost, instant adaptation):
    Uses pure-Python TF-IDF Cosine Similarity (with Arabic normalization) weighted by
    real-world outcome & human edits. When `register_pack` is provided, its `seed_corpus`
    provides high-quality cold-start exemplars while strictly prioritizing the user's own
    real human-edited / high-engagement winners as they accumulate.
    """
    if top_k <= 0:
        return []

    candidates = extract_winner_pairs(
        history_records=history_records,
        platform_id=platform_id,
        include_ai_winners=True,
    )
    for item in candidates:
        item["is_seed"] = False

    seed_items: List[Dict[str, object]] = []
    if register_pack and register_pack.seed_corpus:
        for pair in register_pack.seed_corpus:
            seed_items.append(
                {
                    "input_text": pair.input_text.strip(),
                    "output_text": pair.output_text.strip(),
                    "raw_output": pair.output_text.strip(),
                    "ai_output": pair.output_text.strip(),
                    "is_human_edited": False,
                    "is_high_engagement": False,
                    "best_score": 0.0,
                    "timestamp": "",
                    "is_seed": True,
                    "seed_platform_id": pair.platform_id,
                    "seed_tags": list(pair.tags or []),
                }
            )

    all_pool: List[Dict[str, object]] = list(candidates) + seed_items
    if not all_pool:
        return []

    docs = [
        " ".join(
            [
                str(item["input_text"]),
                str(item["output_text"]),
                " ".join(str(t) for t in item.get("seed_tags", [])),  # type: ignore[union-attr]
            ]
        ).strip()
        for item in all_pool
    ]
    tfidf_scores = compute_tfidf_cosine_scores(query_text, docs)
    q_rtl = is_rtl_text(query_text)

    scored: List[Tuple[float, Dict[str, object]]] = []
    for item, sim_score in zip(all_pool, tfidf_scores):
        cand_out = str(item["output_text"])
        lang_bonus = 0.10 if (is_rtl_text(cand_out) == q_rtl) else 0.0

        if item.get("is_seed"):
            # Seed corpus solves cold-start cleanly but yields priority to real user winners
            plat_bonus = 0.08 if item.get("seed_platform_id") == platform_id else 0.0
            total = sim_score + lang_bonus + plat_bonus
        else:
            # User history winners (especially human-edited & high-engagement) always win priority
            user_tier_bonus = 0.40
            high_bonus = 0.45 if item["is_high_engagement"] else 0.0
            human_bonus = 0.35 if item["is_human_edited"] else 0.0
            score_bonus = min(0.20, (float(item["best_score"]) / 9.0) * 0.20)
            total = (
                sim_score
                + lang_bonus
                + user_tier_bonus
                + high_bonus
                + human_bonus
                + score_bonus
            )
        scored.append((total, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    selected = [item for _, item in scored[:top_k]]

    formatted: List[str] = []
    for item in selected:
        out_txt = str(item["output_text"])
        if format_as_pairs:
            if item.get("is_seed"):
                pack_label = register_pack.id if register_pack else "seed"
                tag = f"Register Seed Exemplar ({pack_label})"
            else:
                tag = (
                    "High-Engagement Human Winner"
                    if item["is_high_engagement"] and item["is_human_edited"]
                    else (
                        "High-Engagement Winner"
                        if item["is_high_engagement"]
                        else (
                            "Human-Edited Winner"
                            if item["is_human_edited"]
                            else "Top Saved Winner"
                        )
                    )
                )
            concept_preview = str(item["input_text"])[:180]
            formatted.append(
                f"[{tag}]\nInput note: {concept_preview}\nWinning voice output:\n{out_txt}"
            )
        else:
            formatted.append(out_txt)
    return formatted


def compute_deterministic_voice_alignment(
    candidate: str,
    reference: str,
) -> float:
    """
    Deterministic 0.0..1.0 style/voice alignment score comparing `candidate` to `reference`:
    - Line-break / paragraph rhythm similarity
    - Sentence length cadence similarity
    - Lexical + character-trigram stylistic overlap
    - Zero AI-slop penalty
    """
    cand = (candidate or "").strip()
    ref = (reference or "").strip()
    if not cand or not ref:
        return 0.0

    # 1. Line/paragraph cadence similarity
    cand_lines = [ln for ln in cand.splitlines() if ln.strip()]
    ref_lines = [ln for ln in ref.splitlines() if ln.strip()]
    line_ratio = min(len(cand_lines), len(ref_lines)) / max(
        1, max(len(cand_lines), len(ref_lines))
    )

    # 2. Length ratio similarity (captures punchy vs long-form voice)
    len_ratio = min(len(cand), len(ref)) / max(1, max(len(cand), len(ref)))

    # 3. Lexical + trigram style overlap
    tok_sim = _jaccard(_normalize_tokens(cand), _normalize_tokens(ref))
    tri_sim = _jaccard(_char_trigrams(cand), _char_trigrams(ref))

    # 4. Penalty for AI-slop clichés not present in the reference
    cand_slop = set(s.lower() for s in detect_ai_slop(cand))
    ref_slop = set(s.lower() for s in detect_ai_slop(ref))
    extra_slop = len(cand_slop - ref_slop)
    slop_penalty = min(0.30, extra_slop * 0.15)

    raw = 0.25 * line_ratio + 0.25 * len_ratio + 0.30 * tok_sim + 0.20 * tri_sim
    return round(max(0.0, min(1.0, raw - slop_penalty)), 4)


def compute_voice_nudge_status(
    workspace_id: str,
    platform_id: str,
    history_records: Sequence[OptimizationRecord],
    voice_profiles: Sequence[VoiceProfileRecord],
    threshold: int = AUTO_VOICE_NUDGE_THRESHOLD,
) -> VoiceNudgeStatus:
    """
    Determine whether enough real-world winners (5+ by default) have accumulated since the
    last voice profile update for `(workspace_id, platform_id)`.
    """
    total_winners = 0
    for rec in history_records:
        rec_pid = rec.platform_id or (
            "x_thread" if rec.mode == "thread" else "x_single"
        )
        if rec_pid != platform_id:
            continue
        if is_real_world_winner(rec):
            total_winners += 1

    last_trained = 0
    for vp in voice_profiles:
        if vp.workspace_id == workspace_id and vp.platform_id == platform_id:
            last_trained = max(last_trained, int(vp.trained_on_count or 0))

    new_winners = max(0, total_winners - last_trained)
    return VoiceNudgeStatus(
        workspace_id=workspace_id,
        platform_id=platform_id,
        total_winners=total_winners,
        last_trained_count=last_trained,
        new_winners_since_train=new_winners,
        threshold=threshold,
        should_nudge=new_winners >= threshold,
    )


def run_voice_strategy_ab_benchmark(
    records: Sequence[OptimizationRecord],
    platform_id: str,
    generate_fn: Callable[[str, List[str], str, str, str], Tuple[str, int, float]],
    session_language: str = "auto",
    session_persona: str = "tech_practitioner",
    gepa_compiled_instructions: str = "",
    gepa_compile_tokens: int = 12000,
    gepa_compile_cost_usd: float = 0.045,
    holdout_ratio: float = 0.3,
) -> VoiceABBenchmarkResult:
    """
    Run a reproducible Holdout A/B Benchmark comparing:
      1. `baseline` (no learned voice)
      2. `dynamic_few_shot` (Dynamic Few-Shot Winner Retrieval from train split)
      3. `fixed_gepa` (Compiled GEPA instructions + compilation overhead)

    `generate_fn(input_text, dynamic_examples, compiled_instructions, session_language, session_persona)`
    returns `(generated_output, tokens_used, cost_usd)`.
    """
    eligible = [
        r
        for r in records
        if r.outcome_tag != OUTCOME_TAG_WEAK
        and (r.platform_id or ("x_thread" if r.mode == "thread" else "x_single"))
        == platform_id
        and record_effective_output(r)
    ]
    if len(eligible) < 4:
        raise ValueError(
            "Need at least 4 records for the platform to run a train/holdout A/B benchmark."
        )

    holdout_n = max(2, int(round(len(eligible) * holdout_ratio)))
    if len(eligible) - holdout_n < 2:
        holdout_n = max(1, len(eligible) - 2)

    train_records = list(eligible[:-holdout_n])
    holdout_records = list(eligible[-holdout_n:])

    def _eval_strategy(
        strategy_name: str,
        use_dynamic: bool,
        compiled_instr: str,
        upfront_tokens: int,
        upfront_cost: float,
    ) -> VoiceStrategyMetrics:
        total_tokens = upfront_tokens
        total_cost = upfront_cost
        align_scores: List[float] = []
        lang_ok = 0
        persona_ok = 0

        for rec in holdout_records:
            ref = record_effective_output(rec)
            dyn_examples = (
                retrieve_dynamic_few_shot_winners(
                    query_text=rec.input_text,
                    history_records=train_records,
                    platform_id=platform_id,
                    top_k=3,
                )
                if use_dynamic
                else []
            )
            out, tok, cost = generate_fn(
                rec.input_text,
                dyn_examples,
                compiled_instr,
                session_language,
                session_persona,
            )
            total_tokens += int(tok)
            total_cost += float(cost)

            align = compute_deterministic_voice_alignment(out, ref)
            align_scores.append(align)

            expected_rtl = (
                True
                if session_language == "ar"
                else (False if session_language == "en" else is_rtl_text(rec.input_text))
            )
            if is_rtl_text(out) == expected_rtl:
                lang_ok += 1

            # Verify no conflicting AI-slop / persona hijack
            if not detect_ai_slop(out):
                persona_ok += 1

        avg_align = sum(align_scores) / len(align_scores)
        lang_rate = lang_ok / len(holdout_records)
        persona_rate = persona_ok / len(holdout_records)
        # Composite holdout score on 1..9 scale
        holdout_score = round(
            (0.65 * avg_align + 0.20 * lang_rate + 0.15 * persona_rate) * 9.0, 4
        )
        effective_cost = max(total_cost, 1e-4)
        qpd = round(holdout_score / effective_cost, 2)

        return VoiceStrategyMetrics(
            strategy=strategy_name,
            holdout_score=holdout_score,
            voice_alignment_score=round(avg_align, 4),
            language_preserved_rate=round(lang_rate, 4),
            persona_preserved_rate=round(persona_rate, 4),
            total_tokens=total_tokens,
            total_cost_usd=round(total_cost, 6),
            quality_per_dollar=qpd,
        )

    baseline_m = _eval_strategy("baseline", False, "", 0, 0.0)
    dynamic_m = _eval_strategy("dynamic_few_shot", True, "", 0, 0.0)
    gepa_m = _eval_strategy(
        "fixed_gepa",
        False,
        gepa_compiled_instructions,
        gepa_compile_tokens,
        gepa_compile_cost_usd,
    )

    contenders = [dynamic_m, gepa_m]
    best = max(
        contenders,
        key=lambda m: (m.quality_per_dollar, m.holdout_score),
    )
    reasoning = (
        f"{best.strategy} achieved the highest quality-per-dollar "
        f"({best.quality_per_dollar:.1f} score/$; holdout={best.holdout_score:.2f}/9, "
        f"cost=${best.total_cost_usd:.4f}) vs baseline ({baseline_m.holdout_score:.2f}/9)."
    )
    return VoiceABBenchmarkResult(
        platform_id=platform_id,
        train_count=len(train_records),
        holdout_count=len(holdout_records),
        baseline=baseline_m,
        dynamic_few_shot=dynamic_m,
        fixed_gepa=gepa_m,
        recommended_strategy=best.strategy,
        reasoning=reasoning,
    )
