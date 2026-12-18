"""
DSPy 3.5 GEPA Voice Compiler & Profile Manager (v8 Multi-Platform).
Supports compiling and saving voice profiles per platform_id under `compiled_profiles/`:
- x_single_voice.json, x_thread_voice.json
- linkedin_post_voice.json
- instagram_post_voice.json, instagram_carousel_voice.json
- facebook_post_voice.json
"""

import json
import os
from datetime import datetime
from typing import Any, List, Optional, Sequence, Tuple, Union

import dspy

from post_optimizer.constants import (
    COMPILED_PROFILES_DIR,
    MAX_SCORE,
    PROFILE_FILENAMES,
)
from post_optimizer.core.dspy_modules import (
    SurgicalTweetRefiner,
    TweetEvaluatorModule,
    TweetGenerator,
    make_single_post_reward,
)
from post_optimizer.helpers import (
    clean_tweet_text,
    collect_lm_history_usage,
    format_categories_for_prompt,
    format_evaluation_for_generator,
    format_style_examples,
    normalize_categories,
    parse_style_examples_text,
    platform_effective_length,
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
from post_optimizer.platforms import (
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
)


def is_gepa_available() -> Tuple[bool, str]:
    if not hasattr(dspy, "GEPA"):
        return False, "Upgrade DSPy (`pip install -U dspy>=3.0.0`) to use dspy.GEPA."
    try:
        import gepa  # noqa: F401

        return True, "Ready"
    except ImportError:
        return False, "Package `gepa` is not installed yet. Run: `pip install gepa`"


def get_profile_path(platform_id: str) -> str:
    os.makedirs(COMPILED_PROFILES_DIR, exist_ok=True)
    prof = get_platform_profile(platform_id)
    fname = PROFILE_FILENAMES.get(prof.id, f"{prof.id}_voice.json")
    return os.path.join(COMPILED_PROFILES_DIR, fname)


def _get_meta_path(platform_id: str) -> str:
    return get_profile_path(platform_id).replace(".json", ".meta.json")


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
                    chunks.append(f"[{key}]\n{instr.strip()}")
        return "\n\n".join(chunks)
    except Exception:
        return ""


def get_profile_info(platform_id: str) -> CompiledProfileInfo:
    prof = get_platform_profile(platform_id)
    path = get_profile_path(prof.id)
    exists = os.path.exists(path)
    info = CompiledProfileInfo(mode=prof.id, path=path, exists=exists)
    if not exists:
        return info

    meta_path = _get_meta_path(prof.id)
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            info.saved_at = str(meta.get("saved_at", ""))
            info.num_examples = int(meta.get("num_examples", 0))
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


def delete_compiled_profile(platform_id: str) -> bool:
    removed = False
    for p in (get_profile_path(platform_id), _get_meta_path(platform_id)):
        if os.path.exists(p):
            os.remove(p)
            removed = True
    return removed


def apply_compiled_profile_to_module(module: Any, platform_id: str) -> bool:
    prof = get_platform_profile(platform_id)
    path = get_profile_path(prof.id)
    if not os.path.exists(path):
        return False
    try:
        if prof.kind == "single" and hasattr(module, "base_generate"):
            module.base_generate.load(path)
            if hasattr(module, "rebuild_refine"):
                module.rebuild_refine()
            return True
        if prof.kind == "multi" and hasattr(module, "base_refine"):
            module.base_refine.load(path)
            if hasattr(module, "rebuild_refine"):
                module.rebuild_refine()
            return True
    except Exception:
        return False
    return False


def build_gepa_dataset(
    platform_id: str,
    history_records: Sequence[OptimizationRecord],
    custom_examples_text: str,
    categories: Sequence[Union[CategoryConfig, str]],
    persona: Optional[PersonaPreset] = None,
    language: str = "auto",
    arabic_dialect: str = "professional_modern",
    style_examples: Optional[List[str]] = None,
) -> List[dspy.Example]:
    prof: PlatformProfile = get_platform_profile(platform_id)
    active_persona = persona or get_persona_preset("tech_practitioner")
    cat_configs = normalize_categories(categories)
    formatted_cats = format_categories_for_prompt(cat_configs)
    platform_ctx = build_platform_context_note(
        prof, active_persona, language=language, arabic_dialect=arabic_dialect
    )
    style_text = format_style_examples(style_examples, platform_context=platform_ctx)

    raw_inputs: List[Tuple[str, str]] = []
    seen_concepts = set()

    for rec in history_records:
        concept = (rec.input_text or "").strip()
        if not concept or concept in seen_concepts:
            continue
        rec_pid = rec.platform_id or (
            "x_thread" if rec.mode == "thread" else "x_single"
        )
        if rec_pid != prof.id:
            continue
        if prof.kind == "single" and isinstance(rec.best_output, str):
            raw_inputs.append((concept, rec.best_output.strip()))
            seen_concepts.add(concept)
        elif (
            prof.kind == "multi"
            and isinstance(rec.best_output, list)
            and rec.best_output
        ):
            raw_inputs.append((concept, rec.best_output[0].strip()))
            seen_concepts.add(concept)

    for block in parse_style_examples_text(custom_examples_text):
        cleaned = block.strip()
        if cleaned and cleaned not in seen_concepts:
            raw_inputs.append((cleaned, cleaned))
            seen_concepts.add(cleaned)

    examples: List[dspy.Example] = []
    per_item_max = prof.max_chars - 7 if prof.id == "x_thread" else prof.max_chars

    for concept, ref_out in raw_inputs:
        if prof.kind == "single":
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
            beat = ThreadBeat(
                index=0,
                role="hook",
                key_point="Deliver a compelling opening hook or cover headline from the source concept.",
                transition_goal="Pull the reader seamlessly into the next part.",
            )
            ex = dspy.Example(
                original_text=concept,
                beat=beat,
                prev_tweet="(START - OPENING HOOK / COVER)",
                target_tweet=ref_out[:per_item_max],
                next_tweet="(NEXT PART CONTINUES THE EXPLANATION)",
                critique="Sharpen punchiness, remove generic AI phrasing, and maximize clarity within character budget.",
                failed_attempts="None yet.",
                style_examples=style_text,
                max_chars=per_item_max,
                reference_output=ref_out,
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
    evaluator_module: TweetEvaluatorModule,
    evaluator_lm: dspy.LM,
    adapter: Any,
    categories: Sequence[Union[CategoryConfig, str]],
    platform_id: str = "x_single",
):
    prof = get_platform_profile(platform_id)
    cat_configs = normalize_categories(categories)
    output_field = "improved_tweet" if prof.kind == "single" else "refined_tweet"
    max_chars = prof.max_chars - 7 if prof.id == "x_thread" else prof.max_chars
    reward_fn = make_single_post_reward(
        max_chars=max_chars,
        counts_urls_as_23=prof.counts_urls_as_23,
        hook_fold_chars=prof.hook_fold_chars if prof.kind == "single" else None,
    )

    def gepa_metric(
        gold: dspy.Example,
        pred: dspy.Prediction,
        trace: Any = None,
        pred_name: Optional[str] = None,
        pred_trace: Any = None,
    ) -> dspy.Prediction:
        raw_out = clean_tweet_text(str(getattr(pred, output_field, "")))
        if not raw_out:
            return dspy.Prediction(
                score=0.0,
                feedback="Output was empty. Emit ONLY the final post text with no preamble.",
            )

        eff_len = platform_effective_length(raw_out, prof)
        constraint_score = reward_fn({}, dspy.Prediction(improved_tweet=raw_out))
        if constraint_score < 0.7:
            return dspy.Prediction(
                score=round(constraint_score * 0.3, 4),
                feedback=(
                    f"Hard constraint violation for {prof.name}: text is {eff_len}/{max_chars} chars "
                    f"or contains an AI preamble. Obey <= {max_chars} chars and output ONLY the post text."
                ),
            )

        orig_text = getattr(gold, "input_text", None) or getattr(
            gold, "original_text", ""
        )
        try:
            platform_ctx = build_platform_context_note(
                prof, get_persona_preset("tech_practitioner")
            )
            with dspy.context(lm=evaluator_lm, adapter=adapter, track_usage=True):
                eval_res = evaluator_module(
                    tweet_text=raw_out,
                    categories=cat_configs,
                    original_text=orig_text,
                    current_best_tweet="",
                    platform_context=platform_ctx,
                )
            normalized_score = round(eval_res.weighted_score() / float(MAX_SCORE), 4)
            feedback_text = format_evaluation_for_generator(eval_res)
            if constraint_score < 1.0 and prof.hook_fold_chars:
                feedback_text += (
                    f"\n- Above-the-Fold Warning: Keep the opening paragraph <= {prof.hook_fold_chars} chars "
                    f"so it hooks before '...see more'."
                )
            return dspy.Prediction(score=normalized_score, feedback=feedback_text)
        except Exception as e:
            return dspy.Prediction(
                score=0.2,
                feedback=f"Evaluator failed to score output ({e}); produce cleaner, direct text.",
            )

    return gepa_metric


def compile_voice_with_gepa(
    platform_id: str,
    trainset: List[dspy.Example],
    categories: Sequence[Union[CategoryConfig, str]],
    generator_lm: dspy.LM,
    evaluator_lm: dspy.LM,
    reflection_lm: dspy.LM,
    adapter: Any,
    max_metric_calls: int = 16,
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
    metric = create_gepa_feedback_metric(
        evaluator_module=evaluator,
        evaluator_lm=evaluator_lm,
        adapter=adapter,
        categories=categories,
        platform_id=prof.id,
    )

    snap = snapshot_lm_history(generator_lm, evaluator_lm, reflection_lm)

    # Use smaller minibatch when dataset is small so GEPA completes reflection within free-tier budget
    minibatch_size = 2 if len(trainset) <= 4 else 3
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
        compiled_program = optimizer.compile(student=student, trainset=trainset)

    usage = collect_lm_history_usage(snap, generator_lm, evaluator_lm, reflection_lm)

    # Extract GEPA detailed_results stats if available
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

    save_path = get_profile_path(prof.id)
    compiled_program.save(save_path)

    meta_payload = {
        "mode": prof.id,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_examples": len(trainset),
        "reflection_model": getattr(reflection_lm, "model", ""),
        "generator_model": getattr(generator_lm, "model", ""),
        "adapter_used": type(adapter).__name__,
        "budget_calls": int(max_metric_calls),
        "baseline_val_score": baseline_val,
        "best_val_score": best_val,
        "candidates_explored": candidates_count,
    }
    with open(_get_meta_path(prof.id), "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    return get_profile_info(prof.id), usage
