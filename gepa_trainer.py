"""
DSPy 3.5 GEPA Voice Compiler & Profile Manager.
Compiles TweetGenerator / SurgicalTweetRefiner instructions from the user's winning examples
using rich textual feedback from the LLM-as-a-Judge, and saves profiles under `compiled_profiles/`.
"""

from datetime import datetime
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import dspy
from constants import (
    COMPILED_PROFILES_DIR,
    MAX_SCORE,
    PROFILE_FILENAMES,
    TWEET_MAX_LENGTH,
)
from dspy_modules import (
    SurgicalTweetRefiner,
    TweetEvaluatorModule,
    TweetGenerator,
    tweet_constraints_reward,
)
from helpers import (
    clean_tweet_text,
    collect_lm_history_usage,
    format_categories_for_prompt,
    format_evaluation_for_generator,
    format_style_examples,
    normalize_categories,
    parse_style_examples_text,
    snapshot_lm_history,
    tweet_effective_length,
)
from models import (
    CategoryConfig,
    CompiledProfileInfo,
    OptimizationRecord,
    ThreadBeat,
    TokenUsage,
)


def is_gepa_available() -> Tuple[bool, str]:
    """Check whether both dspy.GEPA and the underlying `gepa` package are installed."""
    if not hasattr(dspy, "GEPA"):
        return False, "Upgrade DSPy (`pip install -U dspy>=3.0.0`) to use dspy.GEPA."
    try:
        import gepa  # noqa: F401
        return True, "Ready"
    except ImportError:
        return False, "Package `gepa` is not installed yet. Run: `pip install gepa`"


def get_profile_path(mode: str) -> str:
    os.makedirs(COMPILED_PROFILES_DIR, exist_ok=True)
    fname = PROFILE_FILENAMES.get(mode, f"{mode}_voice.json")
    return os.path.join(COMPILED_PROFILES_DIR, fname)


def _get_meta_path(mode: str) -> str:
    return get_profile_path(mode).replace(".json", ".meta.json")


def _extract_instructions_from_saved_json(path: str) -> str:
    """Read learned prompt instructions from a DSPy `.save()` JSON file."""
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


def get_profile_info(mode: str) -> CompiledProfileInfo:
    path = get_profile_path(mode)
    exists = os.path.exists(path)
    info = CompiledProfileInfo(mode=mode, path=path, exists=exists)
    if not exists:
        return info

    meta_path = _get_meta_path(mode)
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
        except Exception:
            pass

    info.learned_instructions = _extract_instructions_from_saved_json(path)
    return info


def delete_compiled_profile(mode: str) -> bool:
    removed = False
    for p in (get_profile_path(mode), _get_meta_path(mode)):
        if os.path.exists(p):
            os.remove(p)
            removed = True
    return removed


def apply_compiled_profile_to_module(module: Any, mode: str) -> bool:
    """
    Load a GEPA-compiled voice profile into TweetGeneratorModule (`base_generate`)
    or SurgicalTweetRefinerModule (`base_refine`). Returns True if loaded.
    """
    path = get_profile_path(mode)
    if not os.path.exists(path):
        return False
    try:
        if mode == "single" and hasattr(module, "base_generate"):
            module.base_generate.load(path)
            if hasattr(module, "rebuild_refine"):
                module.rebuild_refine()
            return True
        if mode == "thread" and hasattr(module, "base_refine"):
            module.base_refine.load(path)
            if hasattr(module, "rebuild_refine"):
                module.rebuild_refine()
            return True
    except Exception:
        return False
    return False


def build_gepa_dataset(
    mode: str,
    history_records: Sequence[OptimizationRecord],
    custom_examples_text: str,
    categories: Sequence[Union[CategoryConfig, str]],
    style_examples: Optional[List[str]] = None,
) -> List[dspy.Example]:
    """
    Build a DSPy trainset from `optimization_history.json` plus any custom concepts/tweets
    pasted by the user (separated by blank lines or '---').
    """
    cat_configs = normalize_categories(categories)
    formatted_cats = format_categories_for_prompt(cat_configs)
    style_text = format_style_examples(style_examples)

    raw_inputs: List[Tuple[str, str]] = []  # (concept, reference_output)
    seen_concepts = set()

    for rec in history_records:
        concept = (rec.input_text or "").strip()
        if not concept or concept in seen_concepts:
            continue
        if mode == "single" and rec.mode == "single" and isinstance(rec.best_output, str):
            raw_inputs.append((concept, rec.best_output.strip()))
            seen_concepts.add(concept)
        elif mode == "thread" and rec.mode == "thread" and isinstance(rec.best_output, list) and rec.best_output:
            raw_inputs.append((concept, rec.best_output[0].strip()))
            seen_concepts.add(concept)

    for block in parse_style_examples_text(custom_examples_text):
        cleaned = block.strip()
        if cleaned and cleaned not in seen_concepts:
            raw_inputs.append((cleaned, cleaned))
            seen_concepts.add(cleaned)

    examples: List[dspy.Example] = []
    for concept, ref_out in raw_inputs:
        if mode == "single":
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
                key_point="Deliver a compelling opening or sharp core point from the source concept.",
                transition_goal="Pull the reader seamlessly into the next tweet.",
            )
            ex = dspy.Example(
                original_text=concept,
                beat=beat,
                prev_tweet="(START OF THREAD - THIS TWEET IS THE HOOK)",
                target_tweet=ref_out[:TWEET_MAX_LENGTH],
                next_tweet="(NEXT TWEET CONTINUES THE EXPLANATION)",
                critique="Sharpen hook punchiness, remove generic AI phrasing, and maximize clarity within character budget.",
                failed_attempts="None yet.",
                style_examples=style_text,
                max_chars=TWEET_MAX_LENGTH - 7,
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
    mode: str = "single",
):
    """
    Create a GEPAFeedbackMetric callable returning dspy.Prediction(score=0..1, feedback=str).
    Combines hard X character-limit checks with rich textual feedback from TweetEvaluatorModule.
    """
    cat_configs = normalize_categories(categories)
    output_field = "improved_tweet" if mode == "single" else "refined_tweet"
    max_chars = TWEET_MAX_LENGTH if mode == "single" else TWEET_MAX_LENGTH - 7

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
                feedback="Output was empty. Emit ONLY the final tweet text with no preamble.",
            )

        eff_len = tweet_effective_length(raw_out)
        constraint_score = tweet_constraints_reward(
            {"max_chars": max_chars},
            dspy.Prediction(improved_tweet=raw_out),
        )
        if constraint_score < 1.0:
            return dspy.Prediction(
                score=round(constraint_score * 0.3, 4),
                feedback=(
                    f"Hard constraint violation: tweet is {eff_len}/{max_chars} chars or contains an AI preamble. "
                    f"Shorten ruthlessly to <= {max_chars} chars and output ONLY the tweet text."
                ),
            )

        orig_text = getattr(gold, "input_text", None) or getattr(gold, "original_text", "")
        try:
            with dspy.context(lm=evaluator_lm, adapter=adapter, track_usage=True):
                eval_res = evaluator_module(
                    tweet_text=raw_out,
                    categories=cat_configs,
                    original_text=orig_text,
                    current_best_tweet="",
                )
            normalized_score = round(eval_res.weighted_score() / float(MAX_SCORE), 4)
            feedback_text = format_evaluation_for_generator(eval_res)
            return dspy.Prediction(score=normalized_score, feedback=feedback_text)
        except Exception as e:
            return dspy.Prediction(
                score=0.2,
                feedback=f"Evaluator failed to score output ({e}); produce cleaner, direct text.",
            )

    return gepa_metric


def compile_voice_with_gepa(
    mode: str,
    trainset: List[dspy.Example],
    categories: Sequence[Union[CategoryConfig, str]],
    generator_lm: dspy.LM,
    evaluator_lm: dspy.LM,
    reflection_lm: dspy.LM,
    adapter: Any,
    max_metric_calls: int = 12,
) -> Tuple[CompiledProfileInfo, TokenUsage]:
    """
    Run dspy.GEPA to evolve prompt instructions for the chosen mode, then persist
    both the compiled DSPy program JSON and metadata under `compiled_profiles/`.
    """
    available, reason = is_gepa_available()
    if not available:
        raise RuntimeError(reason)

    if len(trainset) < 2:
        raise ValueError("Provide at least 2 training examples to compile a voice profile with GEPA.")

    student = (
        dspy.ChainOfThought(TweetGenerator)
        if mode == "single"
        else dspy.ChainOfThought(SurgicalTweetRefiner)
    )
    evaluator = TweetEvaluatorModule()
    metric = create_gepa_feedback_metric(
        evaluator_module=evaluator,
        evaluator_lm=evaluator_lm,
        adapter=adapter,
        categories=categories,
        mode=mode,
    )

    snap = snapshot_lm_history(generator_lm, evaluator_lm, reflection_lm)

    optimizer = dspy.GEPA(
        metric=metric,
        max_metric_calls=int(max_metric_calls),
        reflection_lm=reflection_lm,
        track_stats=True,
    )

    with dspy.context(lm=generator_lm, adapter=adapter, track_usage=True):
        compiled_program = optimizer.compile(student=student, trainset=trainset)

    usage = collect_lm_history_usage(snap, generator_lm, evaluator_lm, reflection_lm)

    save_path = get_profile_path(mode)
    compiled_program.save(save_path)

    meta_payload = {
        "mode": mode,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_examples": len(trainset),
        "reflection_model": getattr(reflection_lm, "model", ""),
        "generator_model": getattr(generator_lm, "model", ""),
        "adapter_used": type(adapter).__name__,
        "budget_calls": int(max_metric_calls),
    }
    with open(_get_meta_path(mode), "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    return get_profile_info(mode), usage
