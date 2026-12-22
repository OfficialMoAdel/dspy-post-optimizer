"""Offline Phase 1 (v9) verification tests:
- Zero Streamlit in core/storage/lm_factory/openrouter/utils (clean subprocess check)
- Isolated LM history, USD cost calculation, and honest cached_calls tracking
- PairwiseTournamentOptimizer, explicit polish_draft, and streaming double-billing guard
- Deterministic Lock Hook (100% output.startswith(locked_hook)) + Steering presets
- 4 Arabic dialects, localized Arabic carousel slide numbering, and visual fold preview
- 20-idea (10 AR + 10 EN) benchmark comparing v9 Pairwise vs v8 Hill-Climbing (>=50% token drop, <10% unchanged raw notes)
- Streamlit AppTest for Creator Mode vs DSPy Lab Mode, inline Edit & Save, fold divider, and Lock Hook chip
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch

import dspy
import pytest
from streamlit.testing.v1 import AppTest

from post_optimizer import lm_factory, openrouter, utils
from post_optimizer.core.angles import (
    PairwiseJudgeModule,
    PairwiseTournamentOptimizer,
    ParallelAngleExplorerModule,
)
from post_optimizer.core.evaluator import TweetEvaluatorModule
from post_optimizer.core.hill_climbing import HillClimbingOptimizer
from post_optimizer.core.single_generator import TweetGeneratorModule
from post_optimizer.core.steerer import (
    SurgicalPostSteererModule,
    enforce_locked_prefix,
    extract_first_line_hook,
)
from post_optimizer.core.validators import run_with_optional_stream
from post_optimizer.helpers import (
    collect_lm_history_usage,
    format_thread_for_export,
    snapshot_lm_history,
)
from post_optimizer.models import (
    CategoryConfig,
    CategoryEvaluation,
    ModelPricing,
    SteerResult,
    TokenUsage,
)
from post_optimizer.platforms import (
    ARABIC_DIALECT_PRESETS,
    PLATFORM_PROFILES,
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
)
from post_optimizer.ui.ui_components import split_at_fold_line

APP_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py"
)


class CostTrackingStubLM(dspy.BaseLM):
    """Offline stub LM that records isolated per-instance history entries for token/cost tests."""

    def __init__(
        self,
        model: str = "openrouter/anthropic/claude-sonnet-4.5",
        temperature: float = 0.7,
        rollout_id: int = 0,
    ):
        super().__init__(model=model, temperature=temperature, rollout_id=rollout_id)
        self.history: List[dict] = []

    def copy(self, **kwargs: Any) -> "CostTrackingStubLM":
        merged = {**self.kwargs, **kwargs}
        return CostTrackingStubLM(
            model=self.model,
            temperature=merged.get("temperature", 0.7),
            rollout_id=merged.get("rollout_id", 0),
        )

    def forward(self, prompt=None, messages=None, **kwargs):
        raise AssertionError("Stub LM should never issue network calls")


# =============================================================================
# 1. Zero Streamlit Dependency in Core, Storage, LM Factory, OpenRouter, Utils
# =============================================================================


def test_core_storage_and_lm_factory_import_without_streamlit() -> None:
    script = (
        "import sys\n"
        "import post_optimizer.storage\n"
        "import post_optimizer.lm_factory\n"
        "import post_optimizer.openrouter\n"
        "import post_optimizer.utils\n"
        "import post_optimizer.core.validators\n"
        "import post_optimizer.core.router\n"
        "import post_optimizer.core.evaluator\n"
        "import post_optimizer.core.single_generator\n"
        "import post_optimizer.core.angles\n"
        "import post_optimizer.core.cascade\n"
        "import post_optimizer.core.thread_engine\n"
        "import post_optimizer.core.steerer\n"
        "import post_optimizer.core.hill_climbing\n"
        "import post_optimizer.core.gepa_trainer\n"
        "import post_optimizer.core.dspy_modules\n"
        "assert 'streamlit' not in sys.modules, 'streamlit leaked into core/storage!'\n"
        "print('CLEAN_NO_STREAMLIT')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CLEAN_NO_STREAMLIT" in proc.stdout


def test_lm_factory_live_env_reload_and_isolated_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_env = tmp_path / ".env"
    fake_env.write_text("OPENROUTER_API_KEY=sk-test-first\n", encoding="utf-8")
    monkeypatch.setattr(lm_factory, "ENV_FILE", fake_env)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    assert lm_factory.get_openrouter_api_key() == "sk-test-first"
    fp1 = lm_factory.get_api_key_fingerprint()

    # Updating .env on disk is picked up immediately without process restart
    fake_env.write_text("OPENROUTER_API_KEY=sk-test-second\n", encoding="utf-8")
    assert lm_factory.get_openrouter_api_key() == "sk-test-second"
    assert lm_factory.get_api_key_fingerprint() != fp1

    base = CostTrackingStubLM()
    copy_a = lm_factory.create_isolated_lm(
        "openrouter/test/m", temperature=0.7, base_lm=base
    )
    copy_b = lm_factory.create_isolated_lm(
        "openrouter/test/m", temperature=0.7, base_lm=base
    )
    copy_a.history.append({"usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    assert len(copy_b.history) == 0


# =============================================================================
# 2. USD Cost Accounting & Honest Cache-Hit Counting (No GLOBAL_HISTORY)
# =============================================================================


def test_isolated_usage_usd_cost_and_honest_cache_hits() -> None:
    paid_id = "openrouter/anthropic/claude-sonnet-4.5"
    free_id = "openrouter/meta/llama:free"
    pricing = {
        paid_id: ModelPricing(
            prompt_per_token=3e-6, completion_per_token=15e-6, is_free=False
        ),
        free_id: ModelPricing(
            prompt_per_token=0.0, completion_per_token=0.0, is_free=True
        ),
    }

    lm_paid = CostTrackingStubLM(model=paid_id)
    lm_free = CostTrackingStubLM(model=free_id)
    snap = snapshot_lm_history(lm_paid, lm_free)

    # 1 paid call: 1,000 prompt + 500 completion -> $0.003 + $0.0075 = $0.0105
    lm_paid.history.append(
        {
            "model": paid_id,
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
        }
    )
    # 1 genuine cache hit
    lm_paid.history.append(
        {"model": paid_id, "usage": None, "cache_hit": True}
    )
    # 1 free call returning empty usage (must NOT be miscounted as cached_calls!)
    lm_free.history.append({"model": free_id, "usage": None})

    usage = collect_lm_history_usage(snap, lm_paid, lm_free, pricing_map=pricing)
    assert usage.prompt_tokens == 1000
    assert usage.completion_tokens == 500
    assert usage.total_tokens == 1500
    assert usage.calls == 2  # 1 paid + 1 unreported free call
    assert usage.cached_calls == 1  # Only the genuine cache_hit=True entry
    assert usage.cost_usd == pytest.approx(0.0105)
    assert "$0.0105" in usage.formatted_summary()
    assert openrouter.estimate_usage_cost(
        TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
        paid_id,
        pricing,
    ) == pytest.approx(0.0105)


# =============================================================================
# 3. PairwiseTournamentOptimizer, Explicit polish_draft, & Streaming Guard
# =============================================================================


def test_pairwise_tournament_selects_champion_and_respects_polish_draft() -> None:
    linkedin = get_platform_profile("linkedin_post")
    explorer = ParallelAngleExplorerModule(angles=["Contrarian", "Story", "Tactical"])
    judge = PairwiseJudgeModule()
    evaluator = TweetEvaluatorModule(max_retries=0)

    drafts = iter(
        [
            dspy.Prediction(improved_tweet="Contrarian angle.\n\nConcrete proof."),
            dspy.Prediction(improved_tweet="Story angle.\n\nWe cut bills by 70%."),
            dspy.Prediction(improved_tweet="Tactical angle.\n\n3 steps to ship fast."),
        ]
    )
    explorer.angle_drafter = lambda **kw: next(drafts)  # type: ignore[assignment]

    # Match 1: Contrarian vs Story -> B (Story wins); Match 2: Story vs Tactical -> A (Story wins)
    judge_outcomes = iter(
        [
            dspy.Prediction(winner="B", reasoning="Story has concrete 70% proof."),
            dspy.Prediction(winner="A", reasoning="Story beats checklist tactically."),
        ]
    )
    judge.compare = lambda **kw: next(judge_outcomes)  # type: ignore[assignment]
    evaluator.evaluate = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        evaluations=[CategoryEvaluation(category="Hook", reasoning="Great", score=9)]
    )

    opt = PairwiseTournamentOptimizer(
        angle_explorer=explorer,
        pairwise_judge=judge,
        evaluator=evaluator,
        categories=[CategoryConfig(name="Hook", weight=1.0)],
        generator_lm=CostTrackingStubLM(),
        evaluator_lm=CostTrackingStubLM(temperature=0.0),
        platform=linkedin,
        platform_context="Target Platform: LinkedIn",
        polish_draft=False,
    )
    result = opt.run("raw notes: moved off k8s saved 70%")

    assert result.best_content == "Story angle.\n\nWe cut bills by 70%."
    assert result.winner_index == 1
    assert len(result.candidates) == 3  # Raw notes NOT included when polish_draft=False
    assert len(result.matchups) == 2
    assert result.evaluation is not None and result.evaluation.weighted_score() == 9.0

    # Now verify polish_draft=True includes "Original Draft" as a contender
    drafts2 = iter(
        [
            dspy.Prediction(improved_tweet="Alt 1"),
            dspy.Prediction(improved_tweet="Alt 2"),
            dspy.Prediction(improved_tweet="Alt 3"),
        ]
    )
    explorer.angle_drafter = lambda **kw: next(drafts2)  # type: ignore[assignment]
    judge.compare = lambda **kw: dspy.Prediction(winner="A", reasoning="Keep A")  # type: ignore[assignment]
    opt_polish = PairwiseTournamentOptimizer(
        angle_explorer=explorer,
        pairwise_judge=judge,
        evaluator=evaluator,
        categories=[CategoryConfig(name="Hook", weight=1.0)],
        generator_lm=CostTrackingStubLM(),
        evaluator_lm=CostTrackingStubLM(temperature=0.0),
        platform=linkedin,
        platform_context="Target Platform: LinkedIn",
        polish_draft=True,
    )
    res_polish = opt_polish.run("Already polished LinkedIn post ready for tuning.")
    assert res_polish.candidates[0]["angle"] == "Original Draft"
    assert len(res_polish.candidates) == 4


def test_hill_climbing_does_not_treat_raw_notes_as_baseline_by_default() -> None:
    x_single = get_platform_profile("x_single")
    gen = TweetGeneratorModule(refine_attempts=1, platform=x_single)
    ev = TweetEvaluatorModule(max_retries=0)
    gen.base_generate = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        improved_tweet="Rewritten crisp tweet from raw notes."
    )
    ev.evaluate = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        evaluations=[CategoryEvaluation(category="Clarity", reasoning="ok", score=8)]
    )

    opt = HillClimbingOptimizer(
        generator=gen,
        evaluator=ev,
        categories=[CategoryConfig(name="Clarity", weight=1.0)],
        generator_lm=CostTrackingStubLM(),
        evaluator_lm=CostTrackingStubLM(temperature=0.0),
        platform=x_single,
        max_iterations=0,
        patience=1,
        polish_draft=False,
        enable_streaming=False,
    )
    steps = list(opt.optimize("raw short note"))
    assert len(steps) == 1
    assert steps[0].is_baseline is False
    assert steps[0].best_content == "Rewritten crisp tweet from raw notes."


def test_streaming_mid_stream_failure_never_double_bills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dspy.streaming import StreamResponse

    direct_calls = 0

    class DummyMod(dspy.Module):
        def forward(self, **kwargs):
            nonlocal direct_calls
            direct_calls += 1
            return dspy.Prediction(improved_tweet="should not be called twice")

    def fake_streamify(*args, **kwargs):
        def _stream(**kw):
            yield StreamResponse(
                predict_name="p",
                signature_field_name="improved_tweet",
                chunk="Partial text ",
                is_last_chunk=False,
            )
            raise ConnectionError("SSE dropped mid-stream")

        return _stream

    monkeypatch.setattr(dspy, "streamify", fake_streamify)
    received: List[str] = []

    with pytest.raises(RuntimeError, match="Live stream interrupted"):
        run_with_optional_stream(
            DummyMod(),
            field_name="improved_tweet",
            on_stream_chunk=received.append,
            enable_streaming=True,
            input_text="hi",
        )

    assert received == ["Partial text "]
    # Underlying module must NEVER be re-invoked after partial chunks were billed
    assert direct_calls == 0


# =============================================================================
# 4. Deterministic Lock Hook (100% output.startswith(locked_hook)) & Dialects
# =============================================================================


@pytest.mark.parametrize(
    "locked_hook,llm_output",
    [
        ("Stop over-engineering your deploy pipeline.", "Stop over-engineering your deploy pipeline.\n\nUse one VPS."),
        ("Stop over-engineering your deploy pipeline.", "Completely changed hook!\n\nUse one VPS and Docker Compose."),
        ("Stop over-engineering your deploy pipeline.", "Just a body paragraph with no hook at all."),
        ("Stop over-engineering your deploy pipeline.", '"Stop over-engineering your deploy pipeline."\n\nClean body.'),
        ("أغلب المبرمجين يعقّدون السيرفرات بلا داعٍ.", "مقدمة مختلفة تماماً\n\nابدأ بسيرفر واحد مع Docker Compose."),
        ("أغلب المبرمجين يعقّدون السيرفرات بلا داعٍ.", "أغلب المبرمجين يعقّدون السيرفرات بلا داعٍ.\n\nوفر 80% من التكلفة."),
        ("We cut cloud bills by 80%.", "We cut cloud bills by 80%"),
        ("عرض نهاية الأسبوع وصل!", "جملة جديدة\n\nاطلب الآن عبر الرسائل الخاصة."),
        ("3 mistakes killing your LinkedIn reach:", "3 mistakes killing your LinkedIn reach:\n1. Long intros\n2. Fluff"),
        ("المنافسة مش في السعر، المنافسة في السرعة.", "المنافسة في السرعة.\n\nالعميل بيحب الرد السريع."),
    ],
)
def test_lock_hook_enforces_exact_prefix_100_percent(
    locked_hook: str, llm_output: str
) -> None:
    platform = get_platform_profile("linkedin_post")
    steerer = SurgicalPostSteererModule(platform=platform, repair_attempts=1)
    steerer.steer = lambda **kw: dspy.Prediction(steered_post=llm_output)  # type: ignore[assignment]

    res = steerer(
        original_concept="Original idea",
        current_post=f"{locked_hook}\n\nOld weak body.",
        steering_instruction="Rewrite only the body.",
        locked_prefix=locked_hook,
    )
    assert res.content.startswith(locked_hook)
    assert extract_first_line_hook(res.content) == locked_hook
    assert enforce_locked_prefix(llm_output, locked_hook).startswith(locked_hook)


def test_four_arabic_dialects_carousel_localization_and_fold_preview() -> None:
    assert {
        "professional_modern",
        "egyptian_colloquial",
        "gulf_colloquial",
        "levantine_colloquial",
        "formal_msa",
    }.issubset(set(ARABIC_DIALECT_PRESETS.keys()))
    linkedin = get_platform_profile("linkedin_post")
    persona = get_persona_preset("business_brand")
    ctx_eg = build_platform_context_note(
        linkedin, persona, language="ar", arabic_dialect="egyptian_colloquial"
    )
    assert "عامية مصرية طبيعية" in ctx_eg

    # Arabic carousel export uses 'شريحة 1/2', English uses 'Slide 1/2'
    ar_export = format_thread_for_export(
        ["العنوان الأول للمنتج", "الميزة الأساسية للعملاء"],
        add_numbering=True,
        item_label="Slide",
    )
    assert "شريحة 1/2" in ar_export and "شريحة 2/2" in ar_export

    en_export = format_thread_for_export(
        ["First slide cover", "Second slide insight"],
        add_numbering=True,
        item_label="Slide",
    )
    assert "Slide 1/2" in en_export and "Slide 2/2" in en_export

    # Fold preview splits cleanly at platform thresholds (210 / 125 / 240)
    above, below = split_at_fold_line("word " * 80, fold_chars=210)
    assert len(above) <= 210 and len(below) > 0
    above_ig, below_ig = split_at_fold_line("word " * 50, fold_chars=125)
    assert len(above_ig) <= 125 and len(below_ig) > 0
    above_fb, below_fb = split_at_fold_line("word " * 80, fold_chars=240)
    assert len(above_fb) <= 240 and len(below_fb) > 0


# =============================================================================
# 5. 20-Idea Benchmark (10 AR + 10 EN across 6 Platforms): >=50% Token Drop & <10% Raw Return
# =============================================================================


def test_benchmark_20_ideas_pairwise_vs_v8_hill_climbing() -> None:
    ideas_en = [
        "moved from k8s to one vps saved 75% monthly cloud bill",
        "why most rag pipelines fail on chunk overlap and metadata",
        "sqlite wal mode handles 50k writes per day effortlessly",
        "stop adding microservices before 10k active users",
        "new summer cold brew menu available at our downtown cafe",
        "how we cut llm prompt latency from 6s to 1.4s with xml adapter",
        "3 pricing page fixes that doubled our demo bookings",
        "writing tests with stub lms caught 9 production bugs before launch",
        "why founders should publish customer lessons every tuesday",
        "our handmade leather bags now ship in 48 hours nationwide",
    ]
    ideas_ar = [
        "نقلنا المشروع من Kubernetes لسيرفر VPS واحد ووفرنا 75% من الفاتورة",
        "أغلب مشاكل RAG بتيجي من تقسيم النص الغلط مش من النموذج",
        "SQLite بوضع WAL بتشيل آلاف الطلبات يومياً بدون تعقيد",
        "بلاش تبدأ بـ Microservices قبل ما يكون عندك مستخدمين فعليين",
        "منيو القهوة المثلجة الجديد وصل في فرع وسط البلد بخصم 20%",
        "قللنا زمن استجابة الذكاء الاصطناعي من 6 ثواني لثانية ونص",
        "3 تعديلات في صفحة الأسعار ضاعفت رسائل العملاء في أسبوع",
        "الاختبارات الآلية بدون إنترنت كشفت 9 أخطاء قبل الإطلاق",
        "ليه أصحاب المشاريع لازم يشاركوا قصص العملاء كل أسبوع",
        "شنط الجلد الطبيعي الجديدة متاحة للشحن السريع خلال 48 ساعة",
    ]
    all_20 = ideas_en + ideas_ar
    single_platforms = [
        "x_single",
        "linkedin_post",
        "instagram_post",
        "facebook_post",
    ]
    # Verify all 6 platform profiles are valid and loaded
    assert len(PLATFORM_PROFILES) == 6

    v8_total_tokens = 0
    v9_total_tokens = 0
    v9_unchanged_count = 0

    for idx, idea in enumerate(all_20):
        pid = single_platforms[idx % len(single_platforms)]
        prof = get_platform_profile(pid)
        cats = prof.default_categories

        # --- Simulate v8 baseline: 4-iter Hill-Climbing (baseline + 3-angle synth + 4 iter gen + 4 iter eval = 13 calls) ---
        v8_gen_lm = CostTrackingStubLM()
        v8_eval_lm = CostTrackingStubLM(temperature=0.0)
        v8_gen = TweetGeneratorModule(refine_attempts=1, platform=prof)
        v8_ev = TweetEvaluatorModule(max_retries=0)
        v8_explorer = ParallelAngleExplorerModule()

        def _pred_with_usage(field: str, value: str, p_tok: int, c_tok: int):
            p = dspy.Prediction(**{field: value})
            p.set_lm_usage(
                {"stub/model": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok}}
            )
            return p

        v8_explorer.angle_drafter = lambda **kw: _pred_with_usage("improved_tweet", "Drafted angle post.", 420, 120)  # type: ignore[assignment]
        v8_explorer.synthesizer = lambda **kw: _pred_with_usage("improved_tweet", "Synthesized post.", 650, 140)  # type: ignore[assignment]
        v8_gen.base_generate = lambda **kw: _pred_with_usage("improved_tweet", "Iterated post.", 550, 130)  # type: ignore[assignment]
        v8_ev.evaluate = lambda **kw: _pred_with_usage(  # type: ignore[assignment]
            "evaluations",
            [CategoryEvaluation(category=c.name, reasoning="ok", score=7) for c in cats],
            480,
            180,
        )

        hc = HillClimbingOptimizer(
            generator=v8_gen,
            evaluator=v8_ev,
            categories=cats,
            generator_lm=v8_gen_lm,
            evaluator_lm=v8_eval_lm,
            platform=prof,
            platform_context=f"Target: {prof.name}",
            angle_explorer=v8_explorer,
            max_iterations=4,
            patience=4,
            polish_draft=True,
            enable_streaming=False,
        )
        for step in hc.optimize(idea):
            v8_total_tokens += step.step_usage.total_tokens

        # --- Simulate v9 default: 3-Angle Parallel + 2 Pairwise Judges + 1 Final Rubric (6 compact calls) ---
        v9_explorer = ParallelAngleExplorerModule()
        v9_judge = PairwiseJudgeModule()
        v9_ev = TweetEvaluatorModule(max_retries=0)

        v9_explorer.angle_drafter = lambda **kw: _pred_with_usage(  # type: ignore[assignment]
            "improved_tweet", f"Polished native post for {prof.short_label}: {idea[:40]}!", 320, 90
        )
        v9_judge.compare = lambda **kw: dspy.Prediction(winner="A", reasoning="Sharper hook.")  # type: ignore[assignment]

        def _judge_with_usage(**kw):
            p = dspy.Prediction(winner="A", reasoning="Sharper hook.")
            p.set_lm_usage({"stub/model": {"prompt_tokens": 280, "completion_tokens": 60, "total_tokens": 340}})
            return p

        v9_judge.compare = _judge_with_usage  # type: ignore[assignment]
        v9_ev.evaluate = lambda **kw: _pred_with_usage(  # type: ignore[assignment]
            "evaluations",
            [CategoryEvaluation(category=c.name, reasoning="ok", score=8) for c in cats],
            350,
            110,
        )

        pw = PairwiseTournamentOptimizer(
            angle_explorer=v9_explorer,
            pairwise_judge=v9_judge,
            evaluator=v9_ev,
            categories=cats,
            generator_lm=CostTrackingStubLM(),
            evaluator_lm=CostTrackingStubLM(temperature=0.0),
            platform=prof,
            platform_context=f"Target: {prof.name}",
            polish_draft=False,
        )
        res = pw.run(idea)
        v9_total_tokens += res.usage.total_tokens
        if res.best_content.strip() == idea.strip():
            v9_unchanged_count += 1

    reduction_ratio = 1.0 - (v9_total_tokens / v8_total_tokens)
    unchanged_rate = v9_unchanged_count / len(all_20)
    assert reduction_ratio >= 0.50, f"Expected >=50% token drop, got {reduction_ratio:.1%}"
    assert unchanged_rate < 0.10, f"Expected <10% unchanged raw notes, got {unchanged_rate:.1%}"


# =============================================================================
# 6. Streamlit AppTest: Creator Mode vs Lab Mode, Fold Line, Edit & Save, Lock Hook Chip
# =============================================================================


def _mock_catalog(free_only: bool = False) -> Dict[str, str]:
    models = {"🆓 Stub Free Model [stub/free:free]": "openrouter/stub/free:free"}
    if not free_only:
        models["Claude Sonnet 4.5 [anthropic/claude-sonnet-4.5]"] = (
            "openrouter/anthropic/claude-sonnet-4.5"
        )
    return models


def _patch_app_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_settings: Dict[str, Any],
) -> None:
    settings_file = tmp_path / "settings.json"
    cats_file = tmp_path / "platform_categories.json"
    input_hist = tmp_path / "input_history.json"
    opt_hist = tmp_path / "optimization_history.json"
    profiles_dir = tmp_path / "compiled_profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(json.dumps(initial_settings), encoding="utf-8")

    monkeypatch.setattr(utils, "SETTINGS_FILE", str(settings_file))
    monkeypatch.setattr(utils, "PLATFORM_CATEGORIES_FILE", str(cats_file))
    monkeypatch.setattr(utils, "CATEGORIES_FILE", str(tmp_path / "legacy_cats.json"))
    monkeypatch.setattr(
        utils, "THREAD_CATEGORIES_FILE", str(tmp_path / "legacy_thread_cats.json")
    )
    monkeypatch.setattr(utils, "HISTORY_FILE", str(input_hist))
    monkeypatch.setattr(utils, "OPTIMIZATION_HISTORY_FILE", str(opt_hist))
    monkeypatch.setattr(
        "post_optimizer.core.gepa_trainer.COMPILED_PROFILES_DIR", str(profiles_dir)
    )
    monkeypatch.setattr("post_optimizer.ui.app.fetch_openrouter_models", _mock_catalog)
    monkeypatch.setattr(
        "post_optimizer.ui.app.cached_openrouter_catalog",
        lambda free_only=False: (_mock_catalog(free_only), {}),
    )
    monkeypatch.setattr("post_optimizer.ui.app.initialize_dspy", lambda *a, **kw: True)


def test_apptest_creator_mode_hides_lab_controls_and_toggle_reveals_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_app_env(
        tmp_path,
        monkeypatch,
        initial_settings={
            "selected_model": "openrouter/stub/free:free",
            "evaluator_model": "openrouter/stub/free:free",
            "adapter": "xml",
            "platform_id": "linkedin_post",
            "active_platforms": ["x_single", "linkedin_post"],
            "free_models_only": True,
            "studio_mode": "creator",
        },
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Creator Mode: sidebar hides model/adapter/rubric controls
    sb_labels = [sb.label for sb in at.sidebar.selectbox]
    assert "Anchor Platform" in sb_labels
    assert "Arabic dialect" in sb_labels
    assert "Generator model" not in sb_labels
    assert "DSPy adapter" not in sb_labels

    # Toggle DSPy Lab Mode ON -> reveals Generator model & DSPy adapter
    lab_toggle = next(t for t in at.sidebar.toggle if t.key == "dspy_lab_mode_toggle")
    lab_toggle.set_value(True).run()
    assert not at.exception
    sb_labels_lab = [sb.label for sb in at.sidebar.selectbox]
    assert "Generator model" in sb_labels_lab
    assert "DSPy adapter" in sb_labels_lab


def test_apptest_fold_preview_inline_edit_and_lock_hook_steering_chip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_app_env(
        tmp_path,
        monkeypatch,
        initial_settings={
            "selected_model": "openrouter/stub/free:free",
            "evaluator_model": "openrouter/stub/free:free",
            "adapter": "xml",
            "platform_id": "linkedin_post",
            "active_platforms": ["x_single", "linkedin_post"],
            "free_models_only": True,
            "studio_mode": "creator",
        },
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    long_linkedin = (
        "Most teams waste months on Kubernetes too early.\n\n"
        + "We moved our entire production stack onto a single VPS with Docker Compose and cut our cloud bill by 78% while cutting deploy time from 14 minutes to 22 seconds. " * 2
    )
    at.session_state["optimizing_text"] = "vps vs k8s"
    at.session_state["best_content"] = long_linkedin
    at.run()
    assert not at.exception

    # Visual fold line ('··· see more') must render on long LinkedIn post
    all_md = "\n".join(m.value for m in at.markdown)
    assert "··· see more" in all_md

    # Click '✏️ Edit & save' -> edit text -> Save changes
    edit_btn = next(b for b in at.button if b.key == "toggle_edit_anchor_btn")
    edit_btn.click().run()
    assert not at.exception

    editor = next(ta for ta in at.text_area if ta.key == "inline_edit_single_linkedin_post")
    edited_post = "Locked Hook Line.\n\nManually refined body ready for Cascade."
    editor.set_value(edited_post).run()
    save_btn = next(b for b in at.button if b.key == "save_inline_single_btn")
    save_btn.click().run()
    assert not at.exception
    assert at.session_state["best_content"] == edited_post

    # Click '🔒 Lock First Line & Rewrite Body' chip -> enforces exact locked line 1
    def fake_steer(self, **kwargs):
        locked = kwargs.get("locked_prefix", "")
        return SteerResult(
            content=f"{locked}\n\nCrisper rewritten body under locked hook.",
            instruction_applied=kwargs.get("steering_instruction", ""),
            locked_prefix=locked,
            usage=TokenUsage(prompt_tokens=100, completion_tokens=40, total_tokens=140, calls=1),
        )

    with (
        patch("post_optimizer.ui.app.get_dspy_lm", return_value=SimpleNamespace(history=[], model="stub")),
        patch.object(SurgicalPostSteererModule, "forward", fake_steer),
    ):
        lock_btn = next(b for b in at.button if b.key == "steer_chip_lock_hook")
        lock_btn.click().run()

    assert not at.exception
    assert at.session_state["best_content"].startswith("Locked Hook Line.")
    assert "Crisper rewritten body" in at.session_state["best_content"]
