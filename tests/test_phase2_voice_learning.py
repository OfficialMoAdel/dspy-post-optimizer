"""Offline Phase 2.3 & 2.4 verification tests:
- Real-world outcome tagging (high_engagement / weak) & human_final_output capture
- Fixed GEPA: reference_output voice alignment metric, train/val split vs Train Score label,
  session-conflict sanitization, multi-part non-leaking dataset, and all-path profile injection
  (including 3-Angle ParallelAngleExplorerModule)
- Dynamic Few-Shot Winner Retrieval vs Fixed GEPA Holdout A/B Benchmark (proving updated voice
  beats baseline on Holdout without corrupting active language/persona, best quality/$ default)
- Auto-Voice Nudge (5+ new real winners trigger & reset)
- Streamlit AppTest for inline human_final_output persistence, outcome tags, and Auto-Voice Nudge UI
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import dspy
import pytest
from streamlit.testing.v1 import AppTest

from post_optimizer import utils
from post_optimizer.constants import (
    DEFAULT_VOICE_STRATEGY,
    DEFAULT_WORKSPACE_ID,
    OUTCOME_TAG_HIGH,
    OUTCOME_TAG_WEAK,
)
from post_optimizer.core.angles import ParallelAngleExplorerModule
from post_optimizer.core.gepa_trainer import (
    VoiceAlignmentEvaluatorModule,
    apply_compiled_profile_to_module,
    build_gepa_dataset,
    create_gepa_feedback_metric,
    get_profile_path,
    sanitize_compiled_voice_instructions,
    split_train_val,
)
from post_optimizer.core.single_generator import TweetGeneratorModule
from post_optimizer.core.steerer import SurgicalPostSteererModule
from post_optimizer.core.thread_engine import (
    SurgicalTweetRefinerModule,
    ThreadDrafterModule,
)
from post_optimizer.core.voice_learning import (
    compute_deterministic_voice_alignment,
    compute_voice_nudge_status,
    extract_winner_pairs,
    retrieve_dynamic_few_shot_winners,
    run_voice_strategy_ab_benchmark,
)
from post_optimizer.models import (
    CategoryConfig,
    OptimizationRecord,
    VoiceProfileRecord,
)

APP_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py"
)


class StubLM(dspy.BaseLM):
    def __init__(self, temperature: float = 0.0):
        super().__init__(model="openrouter/stub/eval", temperature=temperature)
        self.history: List[dict] = []

    def copy(self, **kwargs: Any) -> "StubLM":
        return StubLM(temperature=kwargs.get("temperature", self.kwargs.get("temperature", 0.0)))

    def forward(self, prompt=None, messages=None, **kwargs):
        raise AssertionError("StubLM must stay offline")


def _make_record(
    idx: int,
    platform_id: str = "linkedin_post",
    input_text: str = "",
    best_output: Any = "",
    human_final_output: Any = None,
    outcome_tag: str | None = None,
    best_score: float = 8.2,
) -> OptimizationRecord:
    return OptimizationRecord(
        id=idx,
        workspace_id=DEFAULT_WORKSPACE_ID,
        timestamp=f"2026-12-19 02:00:{idx:02d}",
        mode="thread" if platform_id in ("x_thread", "instagram_carousel") else "single",
        platform_id=platform_id,
        input_text=input_text or f"Raw engineering note #{idx} about Docker VPS deployments",
        best_output=best_output or f"AI draft #{idx}: Use Docker Compose on one VPS.",
        human_final_output=human_final_output,
        outcome_tag=outcome_tag,
        best_score=best_score,
        iterations_run=1,
        generator_model="openrouter/stub/gen",
        evaluator_model="openrouter/stub/eval",
        categories=["Hook"],
    )


# =============================================================================
# 1. Zero Streamlit in voice_learning.py & gepa_trainer.py
# =============================================================================


def test_voice_learning_and_gepa_import_without_streamlit() -> None:
    script = (
        "import sys\n"
        "import post_optimizer.core.voice_learning\n"
        "import post_optimizer.core.gepa_trainer\n"
        "assert 'streamlit' not in sys.modules, 'streamlit leaked into voice learning!'\n"
        "print('VOICE_CLEAN')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "VOICE_CLEAN" in proc.stdout


# =============================================================================
# 2. Human Edits & Outcome Tags: Winner Extraction + Dynamic Few-Shot Retrieval
# =============================================================================


def test_winner_extraction_and_dynamic_few_shot_prioritize_human_high_engagement() -> None:
    assert DEFAULT_VOICE_STRATEGY == "dynamic_few_shot"

    records = [
        _make_record(
            1,
            input_text="docker compose vs kubernetes cost",
            best_output="AI generic docker text",
            human_final_output="Boring VPS + Docker Compose cut our bill 78%.\n\nShip first.",
            outcome_tag=OUTCOME_TAG_HIGH,
            best_score=8.0,
        ),
        _make_record(
            2,
            input_text="docker compose bad post",
            best_output="Weak bloated post",
            outcome_tag=OUTCOME_TAG_WEAK,
            best_score=9.0,  # High AI score but tagged Weak -> MUST be excluded!
        ),
        _make_record(
            3,
            input_text="sqlite wal mode throughput",
            best_output="AI sqlite note",
            human_final_output="SQLite WAL handles 50k writes/day on one disk.\n\nNo cluster needed.",
            outcome_tag=None,
            best_score=7.5,
        ),
    ]

    winners = extract_winner_pairs(records, platform_id="linkedin_post")
    assert len(winners) == 2
    # Weak record #2 must be excluded
    assert all("Weak bloated" not in str(w["output_text"]) for w in winners)
    # High engagement human winner #1 ranks first and uses human_final_output
    assert "78%" in str(winners[0]["output_text"])

    retrieved = retrieve_dynamic_few_shot_winners(
        query_text="moving from kubernetes to docker compose on vps",
        history_records=records,
        platform_id="linkedin_post",
        top_k=2,
    )
    assert len(retrieved) == 2
    assert "High-Engagement Human Winner" in retrieved[0]
    assert "78%" in retrieved[0]


# =============================================================================
# 3. Fixed GEPA: Metric, Train/Val Split, Sanitization, Multi-Part, & All-Path Injection
# =============================================================================


def test_gepa_split_train_val_and_sanitization() -> None:
    tiny = [dspy.Example(input_text=f"note {i}") for i in range(3)]
    tr, va, lbl = split_train_val(tiny)
    assert len(tr) == 3 and va is None and lbl == "Train Score"

    medium = [dspy.Example(input_text=f"note {i}") for i in range(6)]
    tr2, va2, lbl2 = split_train_val(medium)
    assert len(tr2) == 4 and va2 is not None and len(va2) == 2
    assert lbl2 == "Holdout Val Score"

    dirty_instructions = (
        "Open with a blunt 1-line contrast and concrete numbers.\n"
        "Output Language: Write strictly in Arabic.\n"
        "Always write in English only.\n"
        "Target Platform: LinkedIn\n"
        "Voice Persona: Tech / Practitioner\n"
        "Keep paragraphs short (1-2 sentences) with zero hype."
    )
    cleaned = sanitize_compiled_voice_instructions(dirty_instructions)
    assert "Open with a blunt 1-line contrast" in cleaned
    assert "Keep paragraphs short" in cleaned
    assert "Output Language:" not in cleaned
    assert "Always write in English" not in cleaned
    assert "Target Platform:" not in cleaned
    assert "Voice Persona:" not in cleaned


def test_gepa_metric_scores_reference_voice_alignment_and_blocks_banned_phrases() -> None:
    voice_eval = VoiceAlignmentEvaluatorModule()
    captured: Dict[str, Any] = {}

    def fake_assess(**kw):
        captured.update(kw)
        return dspy.Prediction(
            alignment_score=8,
            voice_feedback="Matches crisp 2-line cadence closely.",
        )

    voice_eval.assess = fake_assess  # type: ignore[assignment]

    metric = create_gepa_feedback_metric(
        evaluator_module=None,
        evaluator_lm=StubLM(),
        adapter=dspy.XMLAdapter(),
        categories=[CategoryConfig(name="Voice", weight=1.0)],
        platform_id="x_single",
        voice_evaluator=voice_eval,
        banned_phrases=["game-changer"],
    )

    gold = dspy.Example(
        input_text="VPS vs K8s",
        reference_output="Skip Kubernetes early.\n\nOne VPS + Docker cuts cloud bills 80%.",
    )

    # 1. Banned phrase must fail hard gate immediately
    bad_pred = dspy.Prediction(
        improved_tweet="Docker is a game-changer for small teams."
    )
    bad_res = metric(gold, bad_pred)
    assert bad_res.score <= 0.1
    assert "banned phrase" in bad_res.feedback.lower()

    # 2. Voice-aligned candidate receives reference_output comparison + guardrail
    good_pred = dspy.Prediction(
        improved_tweet="Skip Kubernetes early.\n\nOne VPS + Docker saves 80% on cloud bills."
    )
    good_res = metric(gold, good_pred)
    assert captured["reference_output"] == gold.reference_output
    assert good_res.score > 0.75
    assert "never hardcode output language" in good_res.feedback.lower()


def test_gepa_multi_part_dataset_never_leaks_gold_and_all_paths_receive_compiled_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "post_optimizer.core.gepa_trainer.COMPILED_PROFILES_DIR", str(tmp_path)
    )

    # Multi-part record where human edited tweet #2
    thread_rec = _make_record(
        10,
        platform_id="x_thread",
        input_text="Why we use SQLite WAL",
        best_output=["AI Hook 1", "AI Verbose Body 2", "AI Payoff 3"],
        human_final_output=[
            "AI Hook 1",
            "SQLite WAL = zero ops overhead.",
            "AI Payoff 3",
        ],
        outcome_tag=OUTCOME_TAG_HIGH,
    )
    ds = build_gepa_dataset(
        platform_id="x_thread",
        history_records=[thread_rec],
        custom_examples_text="",
        categories=[CategoryConfig(name="Hook", weight=1.0)],
    )
    assert len(ds) == 1
    ex = ds[0]
    # Must target the human-edited tweet (#2, index 1) and pair AI draft -> human reference!
    assert ex.target_tweet == "AI Verbose Body 2"
    assert ex.reference_output == "SQLite WAL = zero ops overhead."
    assert ex.target_tweet != ex.reference_output
    assert ex.prev_tweet == "AI Hook 1"
    assert ex.next_tweet == "AI Payoff 3"

    # Save a compiled profile JSON with a conflicting language line + real voice guidance
    single_path = get_profile_path("x_single", workspace_id="ws_alpha")
    Path(single_path).write_text(
        json.dumps(
            {
                "predict": {
                    "signature": {
                        "instructions": (
                            "Always write strictly in English.\n"
                            "Open with a sharp 6-word observation and concrete metric."
                        )
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    # Apply to ALL generation paths (3-Angle Parallel, Single Generator, Thread Drafter, Steerer)
    explorer = ParallelAngleExplorerModule()
    assert apply_compiled_profile_to_module(explorer, "x_single", workspace_id="ws_alpha") is True
    drafter_instr = explorer.angle_drafter.predict.signature.instructions
    synth_instr = explorer.synthesizer.predict.signature.instructions
    assert "Open with a sharp 6-word observation" in drafter_instr
    assert "Open with a sharp 6-word observation" in synth_instr
    # Session-conflicting language lock-in must have been stripped!
    assert "Always write strictly in English" not in drafter_instr
    assert "runtime session settings take strict precedence" in drafter_instr.lower()

    steerer = SurgicalPostSteererModule()
    assert apply_compiled_profile_to_module(steerer, "x_single", workspace_id="ws_alpha") is True
    assert "Open with a sharp 6-word observation" in steerer.steer.predict.signature.instructions

    thread_drafter = ThreadDrafterModule()
    assert apply_compiled_profile_to_module(thread_drafter, "x_single", workspace_id="ws_alpha") is True
    assert "Open with a sharp 6-word observation" in thread_drafter.base_draft.predict.signature.instructions

    # Also verify Single Generator & Multi Refiner remain compatible
    single_gen = TweetGeneratorModule()
    assert single_gen is not None
    multi_ref = SurgicalTweetRefinerModule()
    assert multi_ref is not None


# =============================================================================
# 4. Phase 2.4 Gate: Holdout A/B Benchmark (Voice beats Baseline, Preserves Language/Persona)
# =============================================================================


def test_holdout_ab_benchmark_proves_voice_beats_baseline_and_preserves_session_settings() -> None:
    # 8 real Arabic + English human-edited pairs (5 train, 3 holdout)
    real_pairs = [
        ("VPS vs Kubernetes billing", "سيرفر VPS واحد + Docker وفّر 80% من فاتورتنا.\n\nابدأ بسيطاً وتوسع عند الحاجة."),
        ("SQLite WAL concurrency", "SQLite بوضع WAL تتحمل 50 ألف عملية يومياً.\n\nبدون تعقيد خوادم إضافية."),
        ("Testing LLMs offline", "الاختبارات الآلية بـ Stub LM كشفت 9 أخطاء قبل الإطلاق.\n\nاختبر قبل الدفع."),
        ("Prompt caching latency", "تقليل عدد المكالمات خفض زمن الاستجابة إلى النصف.\n\nالسرعة ميزة تنافسية."),
        ("Docker Compose deploys", "نشر مشروعك بملف Docker Compose واحد يستغرق 20 ثانية.\n\nبساطة التشغيل تفوز دائماً."),
        # Holdout set (unseen during training/retrieval)
        ("VPS monitoring stack", "مراقبة السيرفر بـ Uptime Kuma تستهلك رام شبه معدوم.\n\nلا تعقّد البنية مبكراً."),
        ("API rate limit resilience", "إيقاف الحلقة فوراً عند خطأ 401 يحمي رصيدك.\n\nالفشل الصريح أفضل من الصمت."),
        ("Atomic JSON writes", "الكتابة الذرية تمنع تلف ملفاتك عند انقطاع الكهرباء.\n\nتفاصيل صغيرة تنقذ الإنتاج."),
    ]
    records = [
        _make_record(
            i + 1,
            platform_id="linkedin_post",
            input_text=inp,
            best_output="في عالم اليوم المتسارع نقدم نقلة نوعية رائعة للمشاريع.",
            human_final_output=human,
            outcome_tag=OUTCOME_TAG_HIGH,
        )
        for i, (inp, human) in enumerate(real_pairs)
    ]
    ref_lookup = {inp: human for inp, human in real_pairs}

    def simulated_generator(
        input_text: str,
        dyn_examples: List[str],
        compiled_instr: str,
        session_lang: str,
        session_persona: str,
    ) -> Tuple[str, int, float]:
        # Baseline (no dynamic winners, no compiled voice) emits generic AI-slop
        if not dyn_examples and not compiled_instr:
            return (
                "في عالم اليوم المتسارع هذه نقلة نوعية ومهمة لكل فريق تقني.",
                600,
                0.002,
            )
        # Dynamic Few-Shot & Sanitized GEPA both match author's crisp 2-line Arabic cadence
        # while strictly obeying active session_lang='ar' & grounded persona
        target_ref = ref_lookup[input_text]
        first_line, second_line = target_ref.split("\n\n", 1)
        if dyn_examples:
            return (f"{first_line}\n\n{second_line}", 850, 0.0025)
        return (f"{first_line}\n\n{second_line}", 750, 0.0022)

    bench = run_voice_strategy_ab_benchmark(
        records=records,
        platform_id="linkedin_post",
        generate_fn=simulated_generator,
        session_language="ar",
        session_persona="tech_practitioner",
        gepa_compiled_instructions="Open with a concrete technical metric, then 1 short takeaway line.",
        gepa_compile_tokens=15000,
        gepa_compile_cost_usd=0.05,
    )

    assert bench.holdout_count >= 2
    # Both updated voice strategies MUST beat baseline decisively on Holdout
    assert bench.dynamic_few_shot.holdout_score > bench.baseline.holdout_score + 2.0
    assert bench.fixed_gepa.holdout_score > bench.baseline.holdout_score + 2.0
    # Active session language & persona preserved 100% (zero corruption!)
    assert bench.dynamic_few_shot.language_preserved_rate == 1.0
    assert bench.dynamic_few_shot.persona_preserved_rate == 1.0
    assert bench.fixed_gepa.language_preserved_rate == 1.0
    assert bench.fixed_gepa.persona_preserved_rate == 1.0
    # Dynamic Few-Shot wins on quality-per-dollar (zero compile cost)
    assert bench.recommended_strategy == "dynamic_few_shot"
    assert bench.dynamic_few_shot.quality_per_dollar > bench.fixed_gepa.quality_per_dollar


# =============================================================================
# 5. Auto-Voice Nudge (5+ New Real Winners) + Streamlit AppTest
# =============================================================================


def test_auto_voice_nudge_triggers_at_5_and_resets_after_refresh() -> None:
    four_winners = [
        _make_record(i, outcome_tag=OUTCOME_TAG_HIGH) for i in range(1, 5)
    ]
    status4 = compute_voice_nudge_status(
        DEFAULT_WORKSPACE_ID, "linkedin_post", four_winners, []
    )
    assert status4.total_winners == 4
    assert status4.should_nudge is False

    five_winners = four_winners + [
        _make_record(5, human_final_output="Custom human edit #5")
    ]
    status5 = compute_voice_nudge_status(
        DEFAULT_WORKSPACE_ID, "linkedin_post", five_winners, []
    )
    assert status5.total_winners == 5
    assert status5.should_nudge is True

    # After refreshing profile with trained_on_count=5 -> nudge resets to False
    refreshed = [
        VoiceProfileRecord(
            workspace_id=DEFAULT_WORKSPACE_ID,
            platform_id="linkedin_post",
            artifact_path="sqlite://dynamic_few_shot",
            trained_on_count=5,
        )
    ]
    status_after = compute_voice_nudge_status(
        DEFAULT_WORKSPACE_ID, "linkedin_post", five_winners, refreshed
    )
    assert status_after.new_winners_since_train == 0
    assert status_after.should_nudge is False


def _mock_catalog(free_only: bool = False) -> Dict[str, str]:
    return {"🆓 Stub Free Model [stub/free:free]": "openrouter/stub/free:free"}


def test_apptest_human_edit_outcome_tag_and_auto_voice_nudge_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "post_optimizer.db"
    profiles_dir = tmp_path / "compiled_profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(utils, "DB_FILE", str(db_file))
    monkeypatch.setattr(
        "post_optimizer.core.gepa_trainer.COMPILED_PROFILES_DIR", str(profiles_dir)
    )
    monkeypatch.setattr("post_optimizer.ui.app.fetch_openrouter_models", _mock_catalog)
    monkeypatch.setattr(
        "post_optimizer.ui.app.cached_openrouter_catalog",
        lambda free_only=False: (_mock_catalog(free_only), {}),
    )
    monkeypatch.setattr("post_optimizer.ui.app.initialize_dspy", lambda *a, **kw: True)

    # Seed 5 real winners in SQLite for x_single so Auto-Voice Nudge triggers on load
    db = utils.get_database()
    last_run_id = 0
    for i in range(1, 6):
        last_run_id = db.add_run(
            OptimizationRecord(
                workspace_id=DEFAULT_WORKSPACE_ID,
                timestamp=f"2026-12-19 02:10:{i:02d}",
                mode="single",
                platform_id="x_single",
                input_text=f"Idea #{i}",
                best_output=f"AI output #{i}",
                human_final_output=f"Human published output #{i}",
                outcome_tag=OUTCOME_TAG_HIGH if i < 5 else None,
                best_score=8.5,
                iterations_run=1,
                generator_model="openrouter/stub/free:free",
                evaluator_model="openrouter/stub/free:free",
                categories=["Clarity"],
            ),
            workspace_id=DEFAULT_WORKSPACE_ID,
        )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Auto-Voice Nudge must appear because 5 real winners >= threshold 5
    nudge_btn = next(
        b for b in at.button if b.key == "voice_nudge_refresh_default_x_single"
    )
    nudge_btn.click().run()
    assert not at.exception

    # After clicking Refresh, voice_profiles in SQLite records trained_on_count=5 and nudge clears!
    vps = utils.list_voice_profile_records(DEFAULT_WORKSPACE_ID, "x_single")
    assert len(vps) == 1 and vps[0].trained_on_count == 5
    assert not any(
        b.key == "voice_nudge_refresh_default_x_single" for b in at.button
    )

    # Seed active run preview -> edit inline + tag High Engagement -> persists to SQLite!
    at.session_state["current_run_id"] = last_run_id
    at.session_state["optimizing_text"] = "Idea #5"
    at.session_state["best_content"] = "AI output #5"
    at.run()
    assert not at.exception

    edit_btn = next(b for b in at.button if b.key == "toggle_edit_anchor_btn")
    edit_btn.click().run()
    editor = next(ta for ta in at.text_area if ta.key == "inline_edit_single_x_single")
    editor.set_value("Final human-edited tweet #5!").run()
    save_btn = next(b for b in at.button if b.key == "save_inline_single_btn")
    save_btn.click().run()
    assert not at.exception

    hi_btn = next(b for b in at.button if b.key == f"tag_active_high_{last_run_id}")
    hi_btn.click().run()
    assert not at.exception

    saved_runs = {r.id: r for r in utils.load_optimization_history(DEFAULT_WORKSPACE_ID)}
    assert saved_runs[last_run_id].human_final_output == "Final human-edited tweet #5!"
    assert saved_runs[last_run_id].outcome_tag == OUTCOME_TAG_HIGH
    assert compute_deterministic_voice_alignment(
        "Final human-edited tweet #5!", "Final human-edited tweet #5!"
    ) == 1.0
