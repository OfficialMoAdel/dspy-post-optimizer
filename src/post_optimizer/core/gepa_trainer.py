"""
DSPy 3.5 GEPA Voice Compiler & Profile Manager (Phase 2.3 / v10 — zero Streamlit dependency).
Key upgrades:
- Evaluates voice/style fidelity against `gold.reference_output` + deterministic PostValidator gate
- True trainset/valset holdout split when >= 4 examples (explicit 'Train Score' label when < 4)
- Separates platform, language, dialect, and persona runtime directives from compiled instructions
  so saved profiles NEVER conflict with active session settings
- Applies compiled voice instructions across ALL generation paths (3-Angle Parallel, Single,
  Thread/Carousel Drafter, Surgical Refiner, and Steerer)
- Fixes multi-part dataset construction (pairs real AI->human edits without leaking gold target_tweet)
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import dspy

from post_optimizer.constants import (
    COMPILED_PROFILES_DIR,
    DEFAULT_WORKSPACE_ID,
    MAX_SCORE,
    MIN_SCORE,
    OUTCOME_TAG_HIGH,
    OUTCOME_TAG_WEAK,
    PROFILE_FILENAMES,
)
from post_optimizer.core.dspy_modules import (
    PostValidator,
    SurgicalTweetRefiner,
    TweetEvaluatorModule,
    TweetGenerator,
)
from post_optimizer.core.voice_learning import (
    compute_deterministic_voice_alignment,
    extract_winner_pairs,
)
from post_optimizer.helpers import (
    clean_tweet_text,
    collect_lm_history_usage,
    extract_prediction_usage,
    format_categories_for_prompt,
    format_style_examples,
    normalize_categories,
    parse_style_examples_text,
    snapshot_lm_history,
)
from post_optimizer.models import (
    CategoryConfig,
    CompiledProfileInfo,
    OptimizationRecord,
    PersonaPreset,
    PlatformProfile,
    ThreadBeat,
    TokenUsage,
)
from post_optimizer.platforms import get_platform_profile

# Patterns that lock a compiled voice profile into a specific language/platform/persona
_SESSION_CONFLICT_LINE_PATTERNS = [
    re.compile(r"^\s*[-*]?\s*(?:always\s+)?write\s+(?:strictly\s+)?in\s+(?:arabic|english|egyptian|gulf|msa)\b", re.IGNORECASE),
    re.compile(r"^\s*[-*]?\s*output\s+language\s*:", re.IGNORECASE),
    re.compile(r"^\s*[-*]?\s*arabic\s+dialect\s*:", re.IGNORECASE),
    re.compile(r"^\s*[-*]?\s*target\s+platform\s*:", re.IGNORECASE),
    re.compile(r"^\s*[-*]?\s*voice\s+persona\s*:", re.IGNORECASE),
    re.compile(r"^\s*[-*]?\s*(?:use|switch\s+to)\s+(?:the\s+)?(?:tech\s*/\s*practitioner|business\s*/\s*brand|educator)\s+persona\b", re.IGNORECASE),
]

_RUNTIME_PRECEDENCE_HEADER = (
    "Learned Author Voice & Cadence (apply ONLY rhythm, hook style, sentence cadence, and tone; "
    "ALWAYS obey the active runtime platform rules, output language, Arabic dialect, and persona "
    "passed in `style_examples` / `platform_context` — runtime session settings take strict precedence):"
)


class VoiceStyleAlignment(dspy.Signature):
    """Compare candidate_post against reference_output (the author's real approved voice)
    given original_text. Score strictly on how closely candidate_post captures the author's
    real voice, rhythm, hook cadence, conciseness, and authenticity while staying factually
    grounded in original_text. Return an integer alignment_score (1-9) and concise feedback
    focused ONLY on reusable voice/style improvements (never instruct a hardcoded language,
    platform name, or persona)."""

    original_text: str = dspy.InputField(desc="Source concept/notes")
    reference_output: str = dspy.InputField(
        desc="Author's real approved/edited post representing target voice"
    )
    candidate_post: str = dspy.InputField(desc="Generated candidate post to evaluate")
    categories: List[str] = dspy.InputField(desc="Weighted rubric criteria")
    alignment_score: int = dspy.OutputField(
        desc=f"Integer score from {MIN_SCORE} to {MAX_SCORE} measuring voice/style match and quality"
    )
    voice_feedback: str = dspy.OutputField(
        desc="Concrete 2-sentence style/cadence feedback on how to match reference_output's voice closer"
    )


class VoiceAlignmentEvaluatorModule(dspy.Module):
    """Evaluates how closely a candidate matches the author's gold reference_output voice."""

    def __init__(self):
        super().__init__()
        self.assess = dspy.ChainOfThought(VoiceStyleAlignment)
        self.last_usage: TokenUsage = TokenUsage()

    def forward(
        self,
        original_text: str,
        reference_output: str,
        candidate_post: str,
        categories: Sequence[Union[CategoryConfig, str]],
    ) -> Tuple[int, str]:
        self.last_usage = TokenUsage()
        cat_configs = normalize_categories(categories)
        res = self.assess(
            original_text=original_text,
            reference_output=reference_output,
            candidate_post=candidate_post,
            categories=format_categories_for_prompt(cat_configs),
        )
        self.last_usage = extract_prediction_usage(res)
        try:
            raw_score = int(getattr(res, "alignment_score", 5))
        except Exception:
            raw_score = 5
        clamped = max(MIN_SCORE, min(MAX_SCORE, raw_score))
        fb = (
            str(getattr(res, "voice_feedback", "") or "").strip()
            or "Match the reference cadence, direct opening hook, and concise phrasing."
        )
        return clamped, fb


def sanitize_compiled_voice_instructions(instructions: str) -> str:
    """
    Strip hardcoded language, dialect, platform, or persona lock-ins from compiled GEPA
    instructions so the saved profile never conflicts with active session settings.
    """
    if not instructions or not instructions.strip():
        return ""
    kept_lines: List[str] = []
    for line in instructions.splitlines():
        if any(pat.search(line) for pat in _SESSION_CONFLICT_LINE_PATTERNS):
            continue
        kept_lines.append(line)
    cleaned = "\n".join(kept_lines).strip()
    return cleaned


def is_gepa_available() -> Tuple[bool, str]:
    if not hasattr(dspy, "GEPA"):
        return False, "Upgrade DSPy (`pip install -U dspy>=3.0.0`) to use dspy.GEPA."
    try:
        import gepa  # noqa: F401

        return True, "Ready"
    except ImportError:
        return False, "Package `gepa` is not installed yet. Run: `pip install gepa`"


_SAFE_WORKSPACE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _validate_workspace_id_for_path(workspace_id: str) -> str:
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
) -> str:
    base_dir = Path(COMPILED_PROFILES_DIR).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    prof = get_platform_profile(platform_id)
    fname = PROFILE_FILENAMES.get(prof.id, f"{prof.id}_voice.json")
    ws = _validate_workspace_id_for_path(workspace_id)
    if ws != DEFAULT_WORKSPACE_ID:
        fname = f"{ws}__{fname}"
    target = (base_dir / fname).resolve()
    if base_dir not in target.parents:
        raise ValueError(f"Unsafe compiled profile path for workspace '{ws}'.")
    return str(target)


def _get_meta_path(
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> str:
    return str(
        Path(get_profile_path(platform_id, workspace_id=workspace_id)).with_suffix(
            ".meta.json"
        )
    )


def _extract_instructions_from_saved_json(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return ""
        chunks: List[str] = []
        for key, val in data.items():
            if isinstance(val, dict):
                sig = val.get("signature") or {}
                instr = sig.get("instructions") or val.get("instructions")
                if isinstance(instr, str) and instr.strip():
                    cleaned = sanitize_compiled_voice_instructions(instr)
                    if cleaned:
                        chunks.append(f"[{key}]\n{cleaned}")
        return "\n\n".join(chunks)
    except Exception:
        return ""


def get_compiled_voice_instructions(
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> str:
    """Read and sanitize the learned voice instructions for `(workspace_id, platform_id)`."""
    prof = get_platform_profile(platform_id)
    path = get_profile_path(prof.id, workspace_id=workspace_id)
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return ""
        parts: List[str] = []
        for val in data.values():
            if isinstance(val, dict):
                sig = val.get("signature") or {}
                instr = sig.get("instructions") or val.get("instructions")
                if isinstance(instr, str) and instr.strip():
                    cleaned = sanitize_compiled_voice_instructions(instr)
                    if cleaned:
                        parts.append(cleaned)
        return "\n\n".join(parts).strip()
    except Exception:
        return ""


def get_profile_info(
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> CompiledProfileInfo:
    prof = get_platform_profile(platform_id)
    path = get_profile_path(prof.id, workspace_id=workspace_id)
    exists = os.path.exists(path)
    info = CompiledProfileInfo(mode=prof.id, path=path, exists=exists)
    if not exists:
        return info

    meta_path = _get_meta_path(prof.id, workspace_id=workspace_id)
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            info.saved_at = str(meta.get("saved_at", ""))
            info.num_examples = int(meta.get("num_examples", 0))
            info.val_examples = int(meta.get("val_examples", 0))
            info.eval_split_label = str(
                meta.get("eval_split_label")
                or ("Holdout Val Score" if info.val_examples > 0 else "Train Score")
            )
            info.reflection_model = str(meta.get("reflection_model", ""))
            info.generator_model = str(meta.get("generator_model", ""))
            info.adapter_used = str(meta.get("adapter_used", "xml"))
            info.budget_calls = int(meta.get("budget_calls", 0))
            info.baseline_val_score = meta.get("baseline_val_score")
            info.best_val_score = meta.get("best_val_score")
            info.candidates_explored = int(meta.get("candidates_explored", 0))
        except Exception:
            pass

    info.learned_instructions = _extract_instructions_from_saved_json(path)
    return info


def delete_compiled_profile(
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    *,
    sync_db: bool = True,
) -> bool:
    prof = get_platform_profile(platform_id)
    ws = _validate_workspace_id_for_path(workspace_id)
    removed = False
    for p in (
        get_profile_path(prof.id, workspace_id=ws),
        _get_meta_path(prof.id, workspace_id=ws),
    ):
        if os.path.exists(p):
            os.remove(p)
            removed = True

    if sync_db:
        try:
            from post_optimizer.utils import delete_voice_profile_records

            deleted_rows = delete_voice_profile_records(
                workspace_id=ws,
                platform_id=prof.id,
                strategy="gepa",
            )
            if deleted_rows > 0:
                removed = True
        except Exception:
            pass
    return removed


def _inject_voice_into_cot(cot_module: Any, voice_instructions: str) -> bool:
    """Safely append sanitized learned voice guidance onto a ChainOfThought predictor's signature."""
    if not voice_instructions:
        return False
    predict_obj = getattr(cot_module, "predict", cot_module)
    sig = getattr(predict_obj, "signature", None)
    if sig is None or not hasattr(sig, "with_instructions"):
        return False
    base_instr = (getattr(sig, "instructions", "") or "").strip()
    if _RUNTIME_PRECEDENCE_HEADER in base_instr:
        base_instr = base_instr.split(_RUNTIME_PRECEDENCE_HEADER, 1)[0].strip()
    combined = (
        f"{base_instr}\n\n{_RUNTIME_PRECEDENCE_HEADER}\n{voice_instructions}"
    ).strip()
    predict_obj.signature = sig.with_instructions(combined)
    return True


def apply_compiled_profile_to_module(
    module: Any,
    platform_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> bool:
    """
    Apply a workspace/platform compiled voice profile to ANY generation module:
    - TweetGeneratorModule (`base_generate`)
    - ParallelAngleExplorerModule (`angle_drafter` + `synthesizer`)
    - ThreadDrafterModule (`base_draft`)
    - SurgicalTweetRefinerModule (`base_refine`)
    - SurgicalPostSteererModule (`steer`)
    Always preserves runtime platform/language/dialect/persona precedence.
    """
    prof = get_platform_profile(platform_id)
    path = get_profile_path(prof.id, workspace_id=workspace_id)
    if not os.path.exists(path):
        return False

    sanitized_voice = get_compiled_voice_instructions(
        prof.id, workspace_id=workspace_id
    )
    applied = False

    try:
        # 1. Parallel 3-Angle Explorer (default v9 Pairwise & Parallel opening path)
        if hasattr(module, "angle_drafter") and hasattr(module, "synthesizer"):
            ok_a = _inject_voice_into_cot(module.angle_drafter, sanitized_voice)
            ok_s = _inject_voice_into_cot(module.synthesizer, sanitized_voice)
            applied = ok_a or ok_s

        # 2. Single Post Generator
        elif prof.kind == "single" and hasattr(module, "base_generate"):
            module.base_generate.load(path)
            if sanitized_voice:
                _inject_voice_into_cot(module.base_generate, sanitized_voice)
            if hasattr(module, "rebuild_refine"):
                module.rebuild_refine()
            applied = True

        # 3. Multi-Part Surgical Refiner
        elif prof.kind == "multi" and hasattr(module, "base_refine"):
            module.base_refine.load(path)
            if sanitized_voice:
                _inject_voice_into_cot(module.base_refine, sanitized_voice)
            if hasattr(module, "rebuild_refine"):
                module.rebuild_refine()
            applied = True

        # 4. Multi-Part Thread/Carousel Drafter
        elif hasattr(module, "base_draft"):
            applied = _inject_voice_into_cot(module.base_draft, sanitized_voice)

        # 5. Surgical Post Steerer
        elif hasattr(module, "steer"):
            applied = _inject_voice_into_cot(module.steer, sanitized_voice)

        # 6. Multi-Angle Weekly Campaign Generator
        elif hasattr(module, "single_writer") and hasattr(module, "multi_writer"):
            ok_s = _inject_voice_into_cot(module.single_writer, sanitized_voice)
            ok_m = _inject_voice_into_cot(module.multi_writer, sanitized_voice)
            applied = ok_s or ok_m
    except Exception:
        return False
    return applied


def split_train_val(
    examples: Sequence[dspy.Example],
) -> Tuple[List[dspy.Example], Optional[List[dspy.Example]], str]:
    """
    Create a genuine holdout validation split when >= 4 examples are available.
    When < 4 examples exist, return `valset=None` and explicit `'Train Score'` label.
    """
    items = list(examples)
    if len(items) < 4:
        return items, None, "Train Score"
    val_count = 2 if len(items) >= 6 else 1
    return items[:-val_count], items[-val_count:], "Holdout Val Score"


def build_gepa_dataset(
    platform_id: str,
    history_records: Sequence[OptimizationRecord],
    custom_examples_text: str,
    categories: Sequence[Union[CategoryConfig, str]],
    persona: Optional[PersonaPreset] = None,
    language: str = "auto",
    arabic_dialect: str = "professional_modern",
    style_examples: Optional[List[str]] = None,
    fact_vault_text: str = "",
) -> List[dspy.Example]:
    """
    Build GEPA dataset prioritizing real `(input_text, human_final_output)` and high-engagement
    winners while separating session language/persona/platform directives from voice compilation.
    """
    _ = persona, language, arabic_dialect
    prof: PlatformProfile = get_platform_profile(platform_id)
    cat_configs = normalize_categories(categories)
    formatted_cats = format_categories_for_prompt(cat_configs)

    # Keep platform/language/persona session-agnostic during voice compilation so compiled
    # instructions learn ONLY voice/cadence and never conflict with active session settings.
    session_agnostic_ctx = (
        f"Format: {prof.kind} post (max {prof.max_chars} chars per {prof.item_label.lower()}). "
        "Follow active runtime language, dialect, and persona supplied at inference time."
    )
    if fact_vault_text and fact_vault_text.strip():
        session_agnostic_ctx = f"{session_agnostic_ctx}\n\n{fact_vault_text.strip()}"

    style_text = format_style_examples(
        style_examples, platform_context=session_agnostic_ctx
    )

    # Extract prioritized winners (skips 'weak', prefers human_final_output & high_engagement)
    winner_pairs = extract_winner_pairs(
        history_records=history_records,
        platform_id=prof.id,
        include_ai_winners=True,
    )

    examples: List[dspy.Example] = []
    seen_concepts: set[str] = set()
    per_item_max = prof.max_chars - 7 if prof.id == "x_thread" else prof.max_chars

    # 1. Records from SQLite history
    for item in winner_pairs:
        concept = str(item["input_text"]).strip()
        if not concept or concept in seen_concepts:
            continue
        seen_concepts.add(concept)

        if prof.kind == "single":
            ref_out = str(item["output_text"]).strip()
            if not ref_out:
                continue
            ex = dspy.Example(
                input_text=concept,
                categories=formatted_cats,
                current_tweet="",
                previous_evaluation="",
                failed_attempts="None yet.",
                style_examples=style_text,
                reference_output=ref_out,
            ).with_inputs(
                "input_text",
                "categories",
                "current_tweet",
                "previous_evaluation",
                "failed_attempts",
                "style_examples",
            )
            examples.append(ex)
        else:
            raw_final = item["raw_output"]
            raw_ai = item["ai_output"]
            final_parts = (
                [str(p).strip() for p in raw_final if str(p).strip()]
                if isinstance(raw_final, list)
                else [str(raw_final).strip()]
            )
            ai_parts = (
                [str(p).strip() for p in raw_ai if str(p).strip()]
                if isinstance(raw_ai, list)
                else []
            )
            if not final_parts:
                continue

            # Pick the most informative part: first human-edited part if available, else hook (index 0)
            target_idx = 0
            if ai_parts and len(ai_parts) == len(final_parts):
                for idx, (a_part, h_part) in enumerate(zip(ai_parts, final_parts)):
                    if a_part != h_part:
                        target_idx = idx
                        break

            ref_part = final_parts[target_idx]
            # NEVER leak gold `ref_part` directly as input `target_tweet`!
            if (
                ai_parts
                and target_idx < len(ai_parts)
                and ai_parts[target_idx] != ref_part
            ):
                draft_seed = ai_parts[target_idx][:per_item_max]
            else:
                draft_seed = (
                    f"Rough draft note for {prof.item_label} #{target_idx + 1}: "
                    f"{concept[: max(40, per_item_max - 40)]}"
                )[:per_item_max]

            role = (
                "hook"
                if target_idx == 0
                else ("payoff" if target_idx == len(final_parts) - 1 else "body")
            )
            prev_part = (
                final_parts[target_idx - 1]
                if target_idx > 0
                else "(START - OPENING HOOK / COVER)"
            )
            next_part = (
                final_parts[target_idx + 1]
                if target_idx < len(final_parts) - 1
                else "(END - PAYOFF / CTA)"
            )
            beat = ThreadBeat(
                index=target_idx,
                role=role,
                key_point=f"Deliver a crisp {role} aligned with the author's real voice.",
                transition_goal="Maintain natural flow and zero AI fluff.",
            )
            ex = dspy.Example(
                original_text=concept,
                beat=beat,
                prev_tweet=prev_part,
                target_tweet=draft_seed,
                next_tweet=next_part,
                critique="Rewrite this part to match the author's concise, authentic voice within character limits.",
                failed_attempts="None yet.",
                style_examples=style_text,
                max_chars=per_item_max,
                reference_output=ref_part,
            ).with_inputs(
                "original_text",
                "beat",
                "prev_tweet",
                "target_tweet",
                "next_tweet",
                "critique",
                "failed_attempts",
                "style_examples",
                "max_chars",
            )
            examples.append(ex)

    # 2. Custom pasted examples (separated by ---)
    for block in parse_style_examples_text(custom_examples_text):
        cleaned = block.strip()
        if not cleaned or cleaned in seen_concepts:
            continue
        seen_concepts.add(cleaned)
        if prof.kind == "single":
            ex = dspy.Example(
                input_text=cleaned,
                categories=formatted_cats,
                current_tweet="",
                previous_evaluation="",
                failed_attempts="None yet.",
                style_examples=style_text,
                reference_output=cleaned,
            ).with_inputs(
                "input_text",
                "categories",
                "current_tweet",
                "previous_evaluation",
                "failed_attempts",
                "style_examples",
            )
            examples.append(ex)
        else:
            beat = ThreadBeat(
                index=0,
                role="hook",
                key_point="Deliver a compelling opening hook or cover headline.",
                transition_goal="Pull the reader seamlessly into the next part.",
            )
            draft_seed = f"Rough note: {cleaned[: max(40, per_item_max - 20)]}"[
                :per_item_max
            ]
            ex = dspy.Example(
                original_text=cleaned,
                beat=beat,
                prev_tweet="(START - OPENING HOOK / COVER)",
                target_tweet=draft_seed,
                next_tweet="(NEXT PART CONTINUES THE EXPLANATION)",
                critique="Sharpen punchiness and match the author's voice within the character limit.",
                failed_attempts="None yet.",
                style_examples=style_text,
                max_chars=per_item_max,
                reference_output=cleaned[:per_item_max],
            ).with_inputs(
                "original_text",
                "beat",
                "prev_tweet",
                "target_tweet",
                "next_tweet",
                "critique",
                "failed_attempts",
                "style_examples",
                "max_chars",
            )
            examples.append(ex)

    return examples


def create_gepa_feedback_metric(
    evaluator_module: Optional[TweetEvaluatorModule],
    evaluator_lm: dspy.LM,
    adapter: Any,
    categories: Sequence[Union[CategoryConfig, str]],
    platform_id: str = "x_single",
    voice_evaluator: Optional[VoiceAlignmentEvaluatorModule] = None,
    banned_phrases: Optional[Sequence[str]] = None,
):
    """
    GEPA reflection metric evaluating:
    1. Deterministic PostValidator hard constraints (length, URLs, AI preambles, Fact Vault banned_phrases)
    2. Voice & style alignment against `gold.reference_output` (deterministic cadence + LLM voice judge)
    3. Explicit reflection guardrail preventing hardcoded language/platform/persona lock-in
    """
    prof = get_platform_profile(platform_id)
    cat_configs = normalize_categories(categories)
    output_field = "improved_tweet" if prof.kind == "single" else "refined_tweet"
    max_chars = prof.max_chars - 7 if prof.id == "x_thread" else prof.max_chars
    voice_judge = voice_evaluator or VoiceAlignmentEvaluatorModule()

    def gepa_metric(
        gold: dspy.Example,
        pred: dspy.Prediction,
        trace: Any = None,
        pred_name: Optional[str] = None,
        pred_trace: Any = None,
    ) -> dspy.Prediction:
        _ = trace, pred_name, pred_trace
        raw_out = clean_tweet_text(str(getattr(pred, output_field, "")))
        val = PostValidator.validate_single(
            raw_out,
            platform=prof,
            custom_max_chars=max_chars,
            strip_numbering=(prof.kind == "multi"),
            banned_phrases=banned_phrases,
        )
        if not val.is_valid:
            return dspy.Prediction(
                score=0.05 if raw_out else 0.0,
                feedback=(
                    f"Hard constraint violation ({prof.name}): {val.feedback_line()} "
                    "Generalize voice/cadence rules only; never hardcode language or persona."
                ),
            )

        orig_text = getattr(gold, "input_text", None) or getattr(
            gold, "original_text", ""
        )
        ref_output = str(getattr(gold, "reference_output", "") or "").strip()
        det_align = (
            compute_deterministic_voice_alignment(raw_out, ref_output)
            if ref_output
            else 0.5
        )

        try:
            with dspy.context(lm=evaluator_lm, adapter=adapter, track_usage=True):
                if ref_output:
                    llm_score, voice_fb = voice_judge(
                        original_text=orig_text,
                        reference_output=ref_output,
                        candidate_post=raw_out,
                        categories=cat_configs,
                    )
                    llm_norm = llm_score / float(MAX_SCORE)
                    combined = round(0.65 * llm_norm + 0.35 * det_align, 4)
                    feedback_text = (
                        f"Voice Alignment vs Reference ({llm_score}/{MAX_SCORE}, cadence={det_align:.2f}): "
                        f"{voice_fb}"
                    )
                elif evaluator_module is not None:
                    eval_res = evaluator_module(
                        tweet_text=raw_out,
                        categories=cat_configs,
                        original_text=orig_text,
                        current_best_tweet="",
                        platform_context=f"Evaluate clarity and voice for {prof.name}.",
                    )
                    combined = round(eval_res.weighted_score() / float(MAX_SCORE), 4)
                    feedback_text = f"Rubric Score: {eval_res.weighted_score():.2f}/{MAX_SCORE}."
                else:
                    combined = det_align
                    feedback_text = f"Deterministic cadence alignment: {det_align:.2f}."

            if val.warnings:
                combined = round(max(0.0, combined - 0.08), 4)
                feedback_text += f"\n- Warning: {' | '.join(val.warnings)}"

            feedback_text += (
                "\n- Reflection Guardrail: Keep learned instructions focused ONLY on voice, "
                "hook rhythm, and phrasing—never hardcode output language, dialect, platform, or persona."
            )
            return dspy.Prediction(score=combined, feedback=feedback_text)
        except Exception as e:
            return dspy.Prediction(
                score=round(0.2 + 0.3 * det_align, 4),
                feedback=f"Voice evaluator failed ({e}); deterministic cadence alignment={det_align:.2f}.",
            )

    return gepa_metric


def _sanitize_saved_profile_json(path: str) -> None:
    """Clean any session-conflicting directives inside the compiled DSPy JSON artifact on disk."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return
        modified = False
        for val in data.values():
            if not isinstance(val, dict):
                continue
            sig = val.get("signature")
            if isinstance(sig, dict) and isinstance(sig.get("instructions"), str):
                cleaned = sanitize_compiled_voice_instructions(sig["instructions"])
                if cleaned != sig["instructions"]:
                    sig["instructions"] = cleaned
                    modified = True
            elif isinstance(val.get("instructions"), str):
                cleaned = sanitize_compiled_voice_instructions(val["instructions"])
                if cleaned != val["instructions"]:
                    val["instructions"] = cleaned
                    modified = True
        if modified:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def compile_voice_with_gepa(
    platform_id: str,
    trainset: List[dspy.Example],
    categories: Sequence[Union[CategoryConfig, str]],
    generator_lm: dspy.LM,
    evaluator_lm: dspy.LM,
    reflection_lm: dspy.LM,
    adapter: Any,
    max_metric_calls: int = 16,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    banned_phrases: Optional[Sequence[str]] = None,
) -> Tuple[CompiledProfileInfo, TokenUsage]:
    available, reason = is_gepa_available()
    if not available:
        raise RuntimeError(reason)

    if len(trainset) < 2:
        raise ValueError(
            "Provide at least 2 training examples to compile a voice profile with GEPA."
        )

    prof = get_platform_profile(platform_id)
    student = (
        dspy.ChainOfThought(TweetGenerator)
        if prof.kind == "single"
        else dspy.ChainOfThought(SurgicalTweetRefiner)
    )
    evaluator = TweetEvaluatorModule()
    voice_evaluator = VoiceAlignmentEvaluatorModule()
    metric = create_gepa_feedback_metric(
        evaluator_module=evaluator,
        evaluator_lm=evaluator_lm,
        adapter=adapter,
        categories=categories,
        platform_id=prof.id,
        voice_evaluator=voice_evaluator,
        banned_phrases=banned_phrases,
    )

    train_split, val_split, eval_split_label = split_train_val(trainset)
    snap = snapshot_lm_history(generator_lm, evaluator_lm, reflection_lm)

    minibatch_size = 2 if len(train_split) <= 4 else 3
    gepa_kwargs: dict = dict(
        metric=metric,
        max_metric_calls=int(max_metric_calls),
        reflection_lm=reflection_lm,
        track_stats=True,
    )
    try:
        optimizer = dspy.GEPA(reflection_minibatch_size=minibatch_size, **gepa_kwargs)
    except TypeError:
        optimizer = dspy.GEPA(**gepa_kwargs)

    with dspy.context(lm=generator_lm, adapter=adapter, track_usage=True):
        if val_split is not None:
            try:
                compiled_program = optimizer.compile(
                    student=student, trainset=train_split, valset=val_split
                )
            except TypeError:
                compiled_program = optimizer.compile(
                    student=student, trainset=train_split
                )
        else:
            compiled_program = optimizer.compile(student=student, trainset=train_split)

    usage = collect_lm_history_usage(snap, generator_lm, evaluator_lm, reflection_lm)

    baseline_val = None
    best_val = None
    candidates_count = 0
    detailed = getattr(compiled_program, "detailed_results", None)
    if detailed is not None:
        scores = getattr(detailed, "val_aggregate_scores", None) or []
        if scores:
            baseline_val = round(float(scores[0]), 4)
            best_val = round(float(max(scores)), 4)
            candidates_count = len(scores)

    save_path = get_profile_path(prof.id, workspace_id=workspace_id)
    compiled_program.save(save_path)
    _sanitize_saved_profile_json(save_path)

    meta_payload = {
        "mode": prof.id,
        "workspace_id": workspace_id,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_examples": len(train_split),
        "val_examples": len(val_split) if val_split else 0,
        "eval_split_label": eval_split_label,
        "reflection_model": getattr(reflection_lm, "model", ""),
        "generator_model": getattr(generator_lm, "model", ""),
        "adapter_used": type(adapter).__name__,
        "budget_calls": int(max_metric_calls),
        "baseline_val_score": baseline_val,
        "best_val_score": best_val,
        "candidates_explored": candidates_count,
    }
    with open(
        _get_meta_path(prof.id, workspace_id=workspace_id), "w", encoding="utf-8"
    ) as f:
        json.dump(meta_payload, f, indent=2, ensure_ascii=False)

    return get_profile_info(prof.id, workspace_id=workspace_id), usage


# Keep clean reference to outcome constants for external callers
__all__ = [
    "OUTCOME_TAG_HIGH",
    "OUTCOME_TAG_WEAK",
    "VoiceStyleAlignment",
    "VoiceAlignmentEvaluatorModule",
    "sanitize_compiled_voice_instructions",
    "is_gepa_available",
    "get_profile_path",
    "get_compiled_voice_instructions",
    "get_profile_info",
    "delete_compiled_profile",
    "apply_compiled_profile_to_module",
    "split_train_val",
    "build_gepa_dataset",
    "create_gepa_feedback_metric",
    "compile_voice_with_gepa",
]
