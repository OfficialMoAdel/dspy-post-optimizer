"""
Offline Phase 6.1 regression tests for Audit Hardening & High-Impact Bug Fixes:
1. Word-boundary cue matching & cleaned dialect/domain lists in `core/pack_extractor.py`
2. Drift Gate wired into `ThreadDrafterModule`, `SurgicalTweetRefinerModule`, and `SurgicalThreadOptimizer`
3. Prompt + Drift Gate consistency for `language="en"` and `Warmth / Register Dial` overrides
4. Accurate `TokenUsage` & `cost_usd` accounting across Repair and Evaluator Retry calls
5. Arabic-normalized matching in `find_banned_phrases`, `detect_ai_slop`, and `PostValidator`
"""

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import dspy
import pytest
import requests

from post_optimizer import cli, lm_factory, migrations, service, storage, utils
from post_optimizer import db as db_mod
from post_optimizer.core import gepa_trainer
from post_optimizer.core import ingest as ingest_mod
from post_optimizer.core.angles import ParallelAngleExplorerModule
from post_optimizer.core.campaign import MultiAngleCampaignGeneratorModule
from post_optimizer.core.cascade import CascadeRepurposerModule
from post_optimizer.core.drift_gate import (
    CharNgramDialectClassifier,
    _compile_arabic_tolerant_pattern,
    _get_classifier_for_pack,
    evaluate_drift,
)
from post_optimizer.core.evaluator import TweetEvaluatorModule
from post_optimizer.core.glossary import match_glossary_entries
from post_optimizer.core.hill_climbing import SurgicalThreadOptimizer
from post_optimizer.core.pack_extractor import (
    _BRAND_SALES_CUES,
    _EGYPTIAN_CUES,
    _GULF_CUES,
    _LEVANTINE_CUES,
    _TECH_CUES,
    _count_cue_hits,
    detect_dialect_and_warmth,
    extract_and_save_personal_pack,
)
from post_optimizer.core.register_packs import (
    delete_custom_register_pack,
    format_register_pack_context,
    get_register_pack,
    list_register_packs,
    save_custom_register_pack,
)
from post_optimizer.core.single_generator import TweetGeneratorModule
from post_optimizer.core.steerer import (
    SurgicalPostSteererModule,
    enforce_locked_prefix,
)
from post_optimizer.core.thread_engine import (
    SurgicalTweetRefinerModule,
    ThreadDrafterModule,
    ThreadOutlineModule,
)
from post_optimizer.core.validators import PostValidator
from post_optimizer.core.voice_learning import compute_voice_nudge_status
from post_optimizer.helpers import (
    collect_lm_history_usage,
    detect_ai_slop,
    find_banned_phrases,
    render_ai_slop_highlighted_html,
    snapshot_lm_history,
)
from post_optimizer.models import (
    CategoryConfig,
    CategoryEvaluation,
    EvaluationResult,
    FactVaultEntry,
    GlossaryEntry,
    ModelPricing,
    OptimizationRecord,
    RegisterPack,
    SeedCorpusPair,
    ThreadBeat,
    VoiceProfileRecord,
    Workspace,
)
from post_optimizer.platforms import (
    build_conditional_policy_lines,
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
    resolve_effective_dialect,
)
from post_optimizer.storage import StorageError
from post_optimizer.ui.ui_components import _pack_highlight_kwargs


class _IsolatedHistoryFakeLM:
    """Minimal LM stub mimicking `dspy.LM.copy()` returning an isolated empty `.history`."""

    def __init__(self, model: str = "openrouter/test/paid-model", temperature: float = 0.7):
        self.model = model
        self.kwargs: Dict[str, Any] = {"temperature": temperature, "rollout_id": 0}
        self.history: List[Dict[str, Any]] = []

    def copy(self, **kwargs: Any) -> "_IsolatedHistoryFakeLM":
        clone = _IsolatedHistoryFakeLM(
            model=self.model,
            temperature=kwargs.get("temperature", self.kwargs.get("temperature", 0.7)),
        )
        clone.kwargs.update(self.kwargs)
        clone.kwargs.update(kwargs)
        # Isolated fresh history list, matching real dspy.BaseLM.copy()
        clone.history = []
        return clone

    def record_call(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.history.append(
            {
                "model": self.model,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )


# =============================================================================
# 1. Pack Extractor: Word-Boundary Cue Matching & Zero Substring False Positives
# =============================================================================


def test_pack_extractor_word_boundaries_prevent_substring_false_positives() -> None:
    # Contains every historical substring trap:
    # مش -> مشكلة/مشروع/مشاركة, ليه -> عليه/عملية/مالية, زين -> تخزين,
    # ترى -> تريد/مشترين, حدا -> وحدات, هلا -> أهلاً/استهلاك,
    # ببساطة/يعني/بس (removed), pr -> price/project/improve, dm -> admin/readme, git -> digital
    traps = [
        "نناقش اليوم مشكلة إدارة المشروع ومشاركة الفريق عليه لتحسين العملية المالية ببساطة.",
        "كما نراجع تخزين البيانات والوحدات التي تريد الوصول إليها في digital price project admin readme.",
        "أهلاً بكم في استهلاك الطاقة النظيفة وتحسين الموارد للمشترين بوضوح كامل.",
    ]
    from post_optimizer.core.glossary import normalize_arabic_text

    norm = normalize_arabic_text("\n".join(traps).lower())
    assert _count_cue_hits(norm, _EGYPTIAN_CUES) == 0
    assert _count_cue_hits(norm, _GULF_CUES) == 0
    assert _count_cue_hits(norm, _LEVANTINE_CUES) == 0
    assert _count_cue_hits(norm, _TECH_CUES, allow_noun_proclitics=True) == 0
    assert _count_cue_hits(norm, _BRAND_SALES_CUES, allow_noun_proclitics=True) == 0

    dialect, warmth, diag = detect_dialect_and_warmth(traps)
    assert dialect in ("formal_msa", "professional_modern")
    assert warmth in ("formal_calm", "white_arabic")
    assert diag["domain"] == "personal_creator"

    # Real standalone & proclitic cues still match cleanly
    real_norm = normalize_arabic_text("ومش عارف ليه عشان السيرفر والكود في PR على Git أو DM بالسعر".lower())
    assert _count_cue_hits(real_norm, _EGYPTIAN_CUES) >= 3
    assert _count_cue_hits(real_norm, _TECH_CUES, allow_noun_proclitics=True) >= 4
    assert _count_cue_hits(real_norm, _BRAND_SALES_CUES, allow_noun_proclitics=True) >= 2


# =============================================================================
# 2. Drift Gate Wired into ThreadDrafterModule, SurgicalTweetRefinerModule & Optimizer
# =============================================================================


def test_thread_drafter_and_refiner_enforce_register_pack_drift_gate() -> None:
    egy_pack = get_register_pack("egyptian_tech_builder")
    assert egy_pack is not None
    x_thread = get_platform_profile("x_thread")
    beats = [
        ThreadBeat(index=0, role="hook", key_point="Hook", transition_goal="Pull in"),
        ThreadBeat(index=1, role="payoff", key_point="Payoff", transition_goal="Close"),
    ]

    # 2a. ThreadDrafterModule catches anti-bot drift on attempt 0 and repairs on attempt 1
    drafter = ThreadDrafterModule(refine_attempts=2, platform=x_thread)
    draft_calls: List[Dict[str, Any]] = []

    def _fake_draft(**kwargs: Any) -> dspy.Prediction:
        draft_calls.append(kwargs)
        if len(draft_calls) == 1:
            return dspy.Prediction(
                tweets=[
                    "في عالم اليوم المتسارع، هذا السيرفر ليس مجرد أداة بل هو ثورة حقيقية.",
                    "وفي الختام لا تتردد في مشاركتنا رأيك في التعليقات أدناه.",
                ]
            )
        return dspy.Prediction(
            tweets=[
                "أغلب الفرق بتضيع وقتها في تعقيد السيرفرات قبل أول 100 مستخدم.",
                "ابدأ بـ VPS واحد مع Docker Compose ووفر 75% من الفاتورة.",
            ]
        )

    drafter.base_draft = _fake_draft  # type: ignore[assignment]
    out_tweets = drafter(
        input_text="VPS vs Kubernetes",
        beats=beats,
        max_chars=273,
        register_pack=egy_pack,
    )
    assert len(draft_calls) == 2
    assert "Drift Repair:" in draft_calls[1]["style_examples"]
    assert "Docker Compose" in out_tweets[1]

    # 2b. SurgicalTweetRefinerModule catches anti-bot template on attempt 0 and repairs on attempt 1
    refiner = SurgicalTweetRefinerModule(refine_attempts=2, platform=x_thread)
    ref_calls: List[Dict[str, Any]] = []

    def _fake_refine(**kwargs: Any) -> dspy.Prediction:
        ref_calls.append(kwargs)
        if len(ref_calls) == 1:
            return dspy.Prediction(
                refined_tweet="في عالم اليوم المتسارع، يُعدّ Docker Compose بمثابة نقلة نوعية."
            )
        return dspy.Prediction(
            refined_tweet="Docker Compose على VPS واحد بيشيل أول 100 مستخدم من غير وجع دماغ."
        )

    refiner.base_refine = _fake_refine  # type: ignore[assignment]
    refined = refiner(
        original_text="VPS vs Kubernetes",
        beat=beats[0],
        prev_tweet="(START)",
        target_tweet="Old hook",
        next_tweet=out_tweets[1],
        critique="Make punchier",
        max_chars=273,
        register_pack=egy_pack,
    )
    assert len(ref_calls) == 2
    assert "Drift Repair:" in ref_calls[1]["failed_attempts"]
    assert "Docker Compose" in refined

    # 2c. SurgicalThreadOptimizer forwards register_pack, warmth_level, language to drafter & refiner
    captured: Dict[str, Any] = {}

    class _SpyOutliner(ThreadOutlineModule):
        def forward(self, **kwargs: Any) -> List[ThreadBeat]:
            return beats

    class _SpyDrafter(ThreadDrafterModule):
        def forward(self, **kwargs: Any) -> List[str]:
            captured["drafter"] = kwargs
            return [
                "نقلنا الخادم من cluster مُدار إلى VPS واحد مع Docker Compose.",
                "انخفضت الفاتورة 75% وأصبح النشر يستغرق أقل من دقيقة.",
            ]

    class _SpyRefiner(SurgicalTweetRefinerModule):
        def forward(self, **kwargs: Any) -> str:
            captured["refiner"] = kwargs
            return "انخفضت فاتورة الاستضافة 75% بفضل الانتقال إلى VPS واحد."

    class _SpyEval:
        last_usage = None

        def __call__(self, **kwargs: Any) -> EvaluationResult:
            from post_optimizer.models import TokenUsage

            self.last_usage = TokenUsage()
            return EvaluationResult(
                evaluations=[CategoryEvaluation(category="Clarity", reasoning="Good", score=8)],
                weights=[1.0],
                weakest_tweet_index=1,
                weakest_tweet_critique="Tighten payoff",
            )

    fake_lm = _IsolatedHistoryFakeLM()
    opt = SurgicalThreadOptimizer(
        outliner=_SpyOutliner(),
        drafter=_SpyDrafter(platform=x_thread),
        refiner=_SpyRefiner(platform=x_thread),
        evaluator=_SpyEval(),  # type: ignore[arg-type]
        categories=[CategoryConfig(name="Clarity", weight=1.0)],
        generator_lm=fake_lm,  # type: ignore[arg-type]
        evaluator_lm=fake_lm,  # type: ignore[arg-type]
        platform=x_thread,
        target_length=2,
        max_iterations=1,
        patience=1,
        register_pack=egy_pack,
        warmth_level="formal_calm",
        language="ar",
    )
    steps = list(opt.optimize("VPS migration"))
    assert len(steps) == 2
    assert captured["drafter"]["register_pack"] is egy_pack
    assert captured["drafter"]["warmth_level"] == "formal_calm"
    assert captured["drafter"]["language"] == "ar"
    assert captured["refiner"]["register_pack"] is egy_pack
    assert captured["refiner"]["warmth_level"] == "formal_calm"
    assert captured["refiner"]["language"] == "ar"


# =============================================================================
# 3. Consistency of `language="en"` & `Warmth Dial` Across Prompt, Drift Gate & UI
# =============================================================================


def test_language_en_and_warmth_dial_consistency() -> None:
    linkedin = get_platform_profile("linkedin_post")
    persona = get_persona_preset("tech_practitioner")
    egy_pack = get_register_pack("egyptian_tech_builder")
    gulf_pack = get_register_pack("gulf_tech_business")
    assert egy_pack is not None and gulf_pack is not None

    # 3a. resolve_effective_dialect rules
    assert resolve_effective_dialect("egyptian_colloquial", egy_pack, "formal_calm") == "formal_msa"
    assert resolve_effective_dialect("egyptian_colloquial", egy_pack, "white_arabic") == "professional_modern"
    assert resolve_effective_dialect("gulf_colloquial", gulf_pack, "warm_brand") == "gulf_colloquial"
    assert resolve_effective_dialect("formal_msa", None, "warm_brand") == "egyptian_colloquial"

    # 3b. language="en" MUST NOT inject Arabic Register Pack directives or prefer_arabic glossary entries
    ws_glossary = [
        GlossaryEntry(source="واجهة", target="واجهة برمجية", kind="prefer_arabic", priority=90),
        GlossaryEntry(source="docker compose", target="Docker Compose", kind="keep_english", priority=95),
    ]
    ctx_en = build_platform_context_note(
        linkedin,
        persona,
        language="en",
        register_pack=egy_pack,
        input_text="Deploying Docker Compose on one VPS with واجهة",
        workspace_glossary=ws_glossary,
        warmth_level="warm_brand",
    )
    assert "Write strictly in natural, fluent English." in ctx_en
    assert "Active Register Pack:" not in ctx_en
    assert "Warmth / Register Dial" not in ctx_en
    assert "عامية مصرية" not in ctx_en
    assert "Prefer natural Arabic" not in ctx_en
    assert "Keep `Docker Compose` in exact English script" in ctx_en

    # 3c. language="ar" + warmth_level="formal_calm" over egyptian_tech_builder avoids dialect contradiction
    ctx_formal = build_platform_context_note(
        linkedin,
        persona,
        language="ar",
        register_pack=egy_pack,
        warmth_level="formal_calm",
    )
    assert "Formal MSA" in ctx_formal
    assert "فصحى رسمية" in ctx_formal
    assert "Write in natural, warm Egyptian Colloquial Arabic" not in ctx_formal

    # 3d. Drift Gate respects warmth_level="formal_calm" / "white_arabic" & language="en"
    clean_formal_ar = (
        "نقلنا الخادم إلى VPS واحد مع Docker Compose من أجل تقليل التكلفة التشغيلية، "
        "حيث أن البنية التي تعتمد على البساطة والتي تبتعد عن التعقيد توفر 75% من الفاتورة الشهرية "
        "علاوة على ذلك تسرّع عملية النشر لتنتهي خلال أقل من دقيقة واحدة بثبات عالٍ."
    )
    # Without warmth override, Egyptian pack flags formal MSA drift
    rep_egy = evaluate_drift(clean_formal_ar, register_pack=egy_pack)
    assert rep_egy.is_clean is False
    assert rep_egy.formal_drift_count >= 2

    # With warmth_level="formal_calm", clean formal Arabic passes cleanly!
    val_formal = PostValidator.validate_single(
        clean_formal_ar,
        platform=linkedin,
        register_pack=egy_pack,
        warmth_level="formal_calm",
        language="ar",
    )
    assert val_formal.is_valid is True

    # Anti-bot templates are STILL blocked even under formal_calm!
    bot_formal_ar = "في عالم اليوم المتسارع، هذا الحل ليس مجرد أداة بل هو ثورة حقيقية."
    val_bot = PostValidator.validate_single(
        bot_formal_ar,
        platform=linkedin,
        register_pack=egy_pack,
        warmth_level="formal_calm",
        language="ar",
    )
    assert val_bot.is_valid is False

    # Under language="en", Arabic drift checks are skipped completely
    rep_en = evaluate_drift(bot_formal_ar, register_pack=egy_pack, language="en")
    assert rep_en.is_clean is True

    # UI highlighter kwargs respect warmth_level & language
    hl_formal = _pack_highlight_kwargs(egy_pack, warmth_level="formal_calm", language="ar")
    assert hl_formal["formal_drift_markers"] is None
    hl_en = _pack_highlight_kwargs(egy_pack, warmth_level="warm_brand", language="en")
    assert hl_en == {"anti_bot_patterns": []}


# =============================================================================
# 4. TokenUsage & USD Cost Accounting Across Repair & Evaluator Retry Calls
# =============================================================================


def test_repair_and_evaluator_retry_usage_and_cost_are_never_lost() -> None:
    pricing = {
        "openrouter/test/paid-model": ModelPricing(
            prompt_per_token=0.001,
            completion_per_token=0.002,
            is_free=False,
        )
    }
    x_single = get_platform_profile("x_single")

    # 4a. SingleGenerator repair attempt merges child LM history into parent LM history
    gen_lm = _IsolatedHistoryFakeLM()
    gen = TweetGeneratorModule(refine_attempts=2, platform=x_single)
    gen_calls = 0

    def _fake_gen(**kwargs: Any) -> dspy.Prediction:
        nonlocal gen_calls
        gen_calls += 1
        dspy.settings.lm.record_call(prompt_tokens=100, completion_tokens=50)
        if gen_calls == 1:
            return dspy.Prediction(improved_tweet="Here is your improved tweet:\nBad preamble.")
        return dspy.Prediction(improved_tweet="Ship small with Docker Compose on one VPS.")

    gen.base_generate = _fake_gen  # type: ignore[assignment]
    snap = snapshot_lm_history(gen_lm)
    with dspy.context(lm=gen_lm):
        out = gen(input_text="VPS", categories=[CategoryConfig(name="Clarity", weight=1.0)])
    assert "Docker Compose" in out
    assert len(gen_lm.history) == 2
    usage = collect_lm_history_usage(snap, gen_lm, pricing_map=pricing)
    assert usage.calls == 2
    assert usage.prompt_tokens == 200
    assert usage.completion_tokens == 100
    assert usage.total_tokens == 300
    assert abs(usage.cost_usd - 0.4) < 1e-6

    # Deduplication when same LM is passed twice
    usage_dedup = collect_lm_history_usage(snap, gen_lm, gen_lm, pricing_map=pricing)
    assert usage_dedup.total_tokens == 300

    # 4b. TweetEvaluatorModule retry merges retry_lm history into parent evaluator LM history
    eval_lm = _IsolatedHistoryFakeLM()
    ev_mod = TweetEvaluatorModule(max_retries=2)
    ev_calls = 0

    def _fake_eval(**kwargs: Any) -> dspy.Prediction:
        nonlocal ev_calls
        ev_calls += 1
        dspy.settings.lm.record_call(prompt_tokens=80, completion_tokens=40)
        if ev_calls == 1:
            return dspy.Prediction(evaluations=[])  # Triggers retry
        return dspy.Prediction(
            evaluations=[CategoryEvaluation(category="Clarity", reasoning="Solid", score=8)]
        )

    ev_mod.evaluate = _fake_eval  # type: ignore[assignment]
    snap_ev = snapshot_lm_history(eval_lm)
    with dspy.context(lm=eval_lm):
        ev_res = ev_mod(
            tweet_text="Ship small.",
            categories=[CategoryConfig(name="Clarity", weight=1.0)],
        )
    assert ev_res.weighted_score() == 8.0
    assert len(eval_lm.history) == 2
    ev_usage = collect_lm_history_usage(snap_ev, eval_lm, pricing_map=pricing)
    assert ev_usage.calls == 2
    assert ev_usage.total_tokens == 240

    # 4c. ParallelAngleExplorerModule, SurgicalPostSteererModule, Cascade & Campaign repairs merge history
    ang_lm = _IsolatedHistoryFakeLM()
    explorer = ParallelAngleExplorerModule(angles=["Bold — test"])
    ang_calls = 0

    def _fake_angle(**kwargs: Any) -> dspy.Prediction:
        nonlocal ang_calls
        ang_calls += 1
        dspy.settings.lm.record_call(prompt_tokens=60, completion_tokens=30)
        if ang_calls == 1:
            return dspy.Prediction(improved_tweet="Here is your post:\nInvalid.")
        return dspy.Prediction(improved_tweet="Valid crisp angle post.")

    explorer.angle_drafter = _fake_angle  # type: ignore[assignment]
    snap_ang = snapshot_lm_history(ang_lm)
    with dspy.context(lm=ang_lm):
        _, valid, _ = explorer.draft_angles(
            input_text="Ship small",
            categories=[CategoryConfig(name="Clarity", weight=1.0)],
            platform=x_single,
            repair_invalid=True,
        )
    assert len(valid) == 1
    assert collect_lm_history_usage(snap_ang, ang_lm).total_tokens == 180

    steer_lm = _IsolatedHistoryFakeLM()
    steerer = SurgicalPostSteererModule(platform=x_single, repair_attempts=2)
    steer_calls = 0

    def _fake_steer(**kwargs: Any) -> dspy.Prediction:
        nonlocal steer_calls
        steer_calls += 1
        dspy.settings.lm.record_call(prompt_tokens=50, completion_tokens=25)
        if steer_calls == 1:
            return dspy.Prediction(steered_post="Here is your rewrite:\nBad.")
        return dspy.Prediction(steered_post="Clean steered post.")

    steerer.steer = _fake_steer  # type: ignore[assignment]
    snap_st = snapshot_lm_history(steer_lm)
    with dspy.context(lm=steer_lm):
        st_res = steerer(
            original_concept="Ship small",
            current_post="Old post",
            steering_instruction="Tighten",
        )
    assert st_res.content == "Clean steered post."
    assert collect_lm_history_usage(snap_st, steer_lm).total_tokens == 150

    casc_lm = _IsolatedHistoryFakeLM()
    repurposer = CascadeRepurposerModule(repair_attempts=1)
    casc_calls = 0

    def _fake_casc(**kwargs: Any) -> dspy.Prediction:
        nonlocal casc_calls
        casc_calls += 1
        dspy.settings.lm.record_call(prompt_tokens=70, completion_tokens=30)
        if casc_calls == 1:
            return dspy.Prediction(adapted_content="Here is your post:\nBad.", visual_suggestion="")
        return dspy.Prediction(adapted_content="Clean LinkedIn adaptation.", visual_suggestion="")

    repurposer.single_adapter = _fake_casc  # type: ignore[assignment]
    snap_c = snapshot_lm_history(casc_lm)
    with dspy.context(lm=casc_lm):
        drafts = repurposer(
            original_concept="Ship small",
            source_platform=x_single,
            anchor_content="Ship small.",
            target_platform_ids=["linkedin_post"],
            persona=get_persona_preset("tech_practitioner"),
        )
    assert drafts[0].error is None
    assert collect_lm_history_usage(snap_c, casc_lm).total_tokens == 200

    camp_lm = _IsolatedHistoryFakeLM()
    camp = MultiAngleCampaignGeneratorModule(repair_attempts=1)
    camp_calls: Dict[str, int] = {}

    def _fake_camp(**kwargs: Any) -> dspy.Prediction:
        key = kwargs["angle_directive"][:30]
        camp_calls[key] = camp_calls.get(key, 0) + 1
        dspy.settings.lm.record_call(prompt_tokens=50, completion_tokens=50)
        if camp_calls[key] == 1 and len(camp_calls) == 1:
            return dspy.Prediction(post_text="Here is your post:\nBad.", visual_suggestion="")
        return dspy.Prediction(post_text="Clean campaign post.", visual_suggestion="")

    camp.single_writer = _fake_camp  # type: ignore[assignment]
    with dspy.context(lm=camp_lm):
        plan = camp(
            source_brief="Ship small",
            platform=x_single,
            angle_ids=["educational", "comparison", "direct_offer"],
            pricing_map=pricing,
        )
    # 3 initial calls + 1 repair call = 4 calls * 100 tokens = 400 tokens
    assert plan.usage.calls == 4
    assert plan.usage.total_tokens == 400
    assert plan.usage.cost_usd > 0.0


# =============================================================================
# 5. Arabic Normalization in `find_banned_phrases`, `detect_ai_slop` & PostValidator
# =============================================================================


def test_arabic_normalized_banned_phrases_and_ai_slop_matching() -> None:
    banned = ["إطلاق العنان", "نقلة نوعية", "game-changer"]

    # Missing hamza, diacritics, tatweel, teh marbuta -> heh, extra whitespace
    assert find_banned_phrases("حان وقت اطلاق العنان لإبداعك اليوم!", banned) == ["إطلاق العنان"]
    assert find_banned_phrases("حان وقت إِطْلاقُ العَنان لإبداعك!", banned) == ["إطلاق العنان"]
    assert find_banned_phrases("إطـــلاق   العنان للمشروع", banned) == ["إطلاق العنان"]
    assert find_banned_phrases("نقدم لك نقله نوعيه في الأداء.", banned) == ["نقلة نوعية"]
    assert find_banned_phrases("This release is a GAME-CHANGER for devs.", banned) == ["game-changer"]

    # English word boundaries remain strict
    assert find_banned_phrases("We delved into the code.", ["delve"]) == []
    assert find_banned_phrases("We delve into the code.", ["delve"]) == ["delve"]

    # detect_ai_slop catches Arabic variants automatically
    assert "إطلاق العنان" in detect_ai_slop("خطوة نحو اطلاق العنان للأفكار.")
    assert "نقلة نوعية" in detect_ai_slop("التحديث يمثل نقله نوعيه حقيقية.")

    # PostValidator blocks variant banned phrases deterministically
    val = PostValidator.validate_single(
        "نقدم لك نقله نوعيه مع اطلاق العنان لمنتجك.",
        platform=get_platform_profile("linkedin_post"),
        banned_phrases=banned,
    )
    assert val.is_valid is False
    assert any("banned phrase" in err.lower() for err in val.errors)

    # Visual highlighter highlights normalized Arabic variants cleanly
    hl_html, matched = render_ai_slop_highlighted_html(
        "خطوة نحو اطلاق العنان لمشروعك.",
        anti_bot_patterns=[],
    )
    assert "slop-mark" in hl_html
    assert any("اطلاق العنان" in m for m in matched)


# =============================================================================
# 6. Phase 6.2: CharNgram Lidstone Alphabet Smoothing & Content-Hash Cache Invalidation
# =============================================================================


def test_char_ngram_lidstone_alphabet_smoothing_and_cache_invalidation() -> None:
    egy_texts = [
        "أغلب المشاريع الصغيرة بتضيع وقتها في تعقيد البنية قبل أول مية مستخدم",
        "لو عايز تحجز حصتك ابعتلنا دلوقتي وهنرشحلك الأنسب لميزانيتك بصراحة",
    ]
    msa_texts = [
        "يعد هذا النهج بمثابة خطوة أساسية من أجل تحقيق الكفاءة التشغيلية للمؤسسة",
        "علاوة على ذلك فإن الاعتماد على الحلول المبتكرة يؤدي إلى تحسين جودة الخدمات",
    ]
    clf = CharNgramDialectClassifier(egyptian_texts=egy_texts, formal_texts=msa_texts)

    # _vocab_size must be the next-character alphabet size (<= 45), NOT thousands of 4-grams
    assert 15 <= clf._vocab_size <= 45

    # Conditional probabilities P(c | ctx) must normalize to 1.0 over the observed alphabet
    alphabet = set()
    for gram in set(clf._egy_grams) | set(clf._msa_grams):
        alphabet.add(gram[-1])
    assert len(alphabet) == clf._vocab_size
    sample_ctx = next(iter(clf._egy_ctx))
    gv = clf.gamma * clf._vocab_size
    prob_sum = sum(
        (clf._egy_grams.get(sample_ctx + ch, 0) + clf.gamma)
        / (clf._egy_ctx.get(sample_ctx, 0) + gv)
        for ch in alphabet
    )
    assert abs(prob_sum - 1.0) < 1e-9

    # Cache invalidates automatically when seed_corpus changes under the same pack ID
    pack_v1 = RegisterPack(
        id="personal_cache_test",
        name="Cache Test",
        dialect="egyptian_colloquial",
        seed_corpus=[
            SeedCorpusPair(
                input_text="idea 1",
                output_text="إحنا بنشتغل بهدوء عشان الشغل يخلص صح من أول مرة من غير لف ودوران.",
            )
        ],
    )
    clf_v1 = _get_classifier_for_pack(pack_v1)
    assert _get_classifier_for_pack(pack_v1) is clf_v1

    pack_v2 = pack_v1.model_copy(
        update={
            "seed_corpus": [
                SeedCorpusPair(
                    input_text="idea 2",
                    output_text="دلوقتي السيرفر شغال زي الفل ومفيش أي تأخير خالص في الرد على العملاء.",
                )
            ]
        }
    )
    clf_v2 = _get_classifier_for_pack(pack_v2)
    assert clf_v2 is not clf_v1


# =============================================================================
# 7. Phase 6.2: SQLite Init & Migration Memoization (Zero Duplicate Writes on Reads)
# =============================================================================


def test_sqlite_init_and_migration_memoized_across_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memo_test.db"
    monkeypatch.setattr(utils, "DB_FILE", str(db_path))
    db_mod.reset_initialized_db_cache()
    migrations.reset_migration_cache()

    init_calls = 0
    wal_pragma_calls = 0
    orig_init_schema = db_mod.Database.init_schema
    orig_connect = db_mod.Database._connect

    def _spy_init(self: db_mod.Database) -> None:
        nonlocal init_calls
        init_calls += 1
        orig_init_schema(self)

    def _spy_connect(self: db_mod.Database, *, set_wal: bool = False):
        nonlocal wal_pragma_calls
        if set_wal:
            wal_pragma_calls += 1
        return orig_connect(self, set_wal=set_wal)

    monkeypatch.setattr(db_mod.Database, "init_schema", _spy_init)
    monkeypatch.setattr(db_mod.Database, "_connect", _spy_connect)

    # First call initializes schema & WAL once and marks migration done
    db = utils.get_database()
    assert db.get_journal_mode() == "wal"
    assert init_calls == 1
    assert wal_pragma_calls == 1

    # Subsequent reads trigger ZERO additional init_schema or WAL PRAGMA writes
    _ = utils.list_workspaces()
    _ = utils.list_facts()
    _ = utils.list_glossary()
    _ = utils.load_settings()
    assert init_calls == 1
    assert wal_pragma_calls == 1

    # Deleting and recreating DB at the same path re-initializes cleanly
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            p.unlink()
    _ = utils.list_workspaces()
    assert init_calls == 2
    assert wal_pragma_calls == 2


# =============================================================================
# 8. Phase 6.2: DB Silent Behaviors Closed (Upserts, Clear Outcome Tag, Sync Runs)
# =============================================================================


def test_db_silent_behaviors_closed_upserts_clear_tag_and_sync_runs(
    tmp_path: Path,
) -> None:
    db = db_mod.Database(db_path=str(tmp_path / "strict_db.db"))

    # 8a. Updating a non-existent or cross-workspace Fact / Glossary raises StorageError
    with pytest.raises(StorageError, match="not found"):
        db.upsert_fact(
            FactVaultEntry(
                id=9999,
                workspace_id="default",
                category="Pricing & Offers",
                content="Ghost fact",
            )
        )
    with pytest.raises(StorageError, match="not found"):
        db.upsert_glossary_entry(
            GlossaryEntry(
                id=9999,
                workspace_id="default",
                source="vps",
                target="VPS",
                kind="keep_english",
            )
        )

    # 8b. update_run_feedback supports clearing outcome_tag back to None while preserving human edits
    run_id = db.add_run(
        OptimizationRecord(
            timestamp="2026-12-23 00:00:00",
            mode="single",
            platform_id="linkedin_post",
            input_text="SQLite WAL tip",
            best_output="AI draft output",
            best_score=8.5,
            iterations_run=1,
            generator_model="openrouter/test/m",
            evaluator_model="openrouter/test/m",
            categories=["Clarity"],
        )
    )
    assert db.update_run_feedback(
        run_id, human_final_output="Human edited output", outcome_tag="high_engagement"
    )
    # Updating human_final_output alone preserves outcome_tag
    assert db.update_run_feedback(run_id, human_final_output="Human edited v2")
    rec_mid = db.list_runs()[0]
    assert rec_mid.human_final_output == "Human edited v2"
    assert rec_mid.outcome_tag == "high_engagement"

    # Explicitly passing outcome_tag=None clears the tag without losing human_final_output
    assert db.update_run_feedback(run_id, outcome_tag=None)
    rec_cleared = db.list_runs()[0]
    assert rec_cleared.outcome_tag is None
    assert rec_cleared.human_final_output == "Human edited v2"

    # Re-tag and clear via clear_outcome_tag=True as well
    assert db.update_run_feedback(run_id, outcome_tag="weak")
    assert db.list_runs()[0].outcome_tag == "weak"
    assert db.update_run_feedback(run_id, clear_outcome_tag=True)
    assert db.list_runs()[0].outcome_tag is None

    # 8c. sync_runs preserves human_final_output & outcome_tag when deduplicating rec.id=None
    synced = db.sync_runs(
        [
            OptimizationRecord(
                id=None,
                timestamp="2026-12-23 00:00:00",
                mode="single",
                platform_id="linkedin_post",
                input_text="SQLite WAL tip",
                best_output="AI draft output updated",
                human_final_output="Synced human publish",
                outcome_tag="high_engagement",
                best_score=8.8,
                iterations_run=1,
                generator_model="openrouter/test/m",
                evaluator_model="openrouter/test/m",
                categories=["Clarity"],
            )
        ]
    )
    assert len(synced) == 1
    assert synced[0].id == run_id
    reloaded = db.list_runs()[0]
    assert reloaded.human_final_output == "Synced human publish"
    assert reloaded.outcome_tag == "high_engagement"


# =============================================================================
# 9. Phase 6.2: GEPA Profile Path-Traversal Defense & SQLite Cleanup on Delete
# =============================================================================


def test_gepa_profile_path_traversal_defense_and_db_cleanup_on_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "gepa_cleanup.db"
    # Deliberately include '.json' in a parent directory name to verify Path.with_suffix safety
    profiles_dir = tmp_path / "profiles.json.dir"
    monkeypatch.setattr(utils, "DB_FILE", str(db_path))
    monkeypatch.setattr(gepa_trainer, "COMPILED_PROFILES_DIR", str(profiles_dir))

    # Path traversal workspace IDs rejected deterministically
    for bad_ws in ("../escape", "a/b", "a\\b", "..", "bad name!"):
        with pytest.raises(ValueError, match="Invalid workspace_id"):
            gepa_trainer.get_profile_path("x_single", workspace_id=bad_ws)

    profile_path = Path(gepa_trainer.get_profile_path("x_single", workspace_id="default"))
    meta_path = Path(gepa_trainer._get_meta_path("x_single", workspace_id="default"))
    assert meta_path.parent == profiles_dir.resolve()
    assert meta_path.name == "x_single_voice.meta.json"

    profile_path.write_text('{"predict": {"instructions": "Be crisp"}}', encoding="utf-8")
    meta_path.write_text('{"num_examples": 5}', encoding="utf-8")

    # Save matching SQLite voice_profiles row with trained_on_count=5
    utils.upsert_voice_profile_record(
        VoiceProfileRecord(
            workspace_id="default",
            platform_id="x_single",
            dialect="egyptian_colloquial",
            strategy="gepa",
            artifact_path=str(profile_path),
            trained_on_count=5,
        )
    )
    assert len(utils.list_voice_profile_records("default", "x_single")) == 1

    # Delete compiled profile -> removes files AND cleans SQLite row so Auto-Voice Nudge resets
    assert gepa_trainer.delete_compiled_profile("x_single", workspace_id="default") is True
    assert not profile_path.exists()
    assert not meta_path.exists()
    assert utils.list_voice_profile_records("default", "x_single") == []

    winners = [
        OptimizationRecord(
            timestamp=f"2026-12-23 00:0{i}:00",
            mode="single",
            platform_id="x_single",
            input_text=f"Idea {i}",
            best_output=f"AI {i}",
            human_final_output=f"Human {i}",
            outcome_tag="high_engagement",
            best_score=8.5,
            iterations_run=1,
            generator_model="m",
            evaluator_model="m",
            categories=["Clarity"],
        )
        for i in range(5)
    ]
    nudge = compute_voice_nudge_status(
        workspace_id="default",
        platform_id="x_single",
        history_records=winners,
        voice_profiles=utils.list_voice_profile_records("default", "x_single"),
    )
    assert nudge.last_trained_count == 0
    assert nudge.should_nudge is True


# =============================================================================
# 10. Phase 6.2: LM Factory Env Precedence & `use_cache` Passthrough
# =============================================================================


def test_lm_factory_env_precedence_and_cache_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_env = tmp_path / ".env"
    fake_env.write_text("OPENROUTER_API_KEY=sk-from-dotenv\n", encoding="utf-8")
    monkeypatch.setattr(lm_factory, "ENV_FILE", fake_env)
    monkeypatch.setattr(service, "ENV_FILE", fake_env)
    monkeypatch.setattr(utils, "DB_FILE", str(tmp_path / "env_doc.db"))

    # 10a. Process environment overrides .env
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-from-process-env")
    assert lm_factory.get_openrouter_api_key() == "sk-from-process-env"
    doc_env = service.doctor_payload(check_network=False)
    assert doc_env["checks"]["api_key"]["source"] == "env_var"

    # 10b. Without process env var, live .env edits are picked up immediately
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert lm_factory.get_openrouter_api_key() == "sk-from-dotenv"
    doc_file = service.doctor_payload(check_network=False)
    assert doc_file["checks"]["api_key"]["source"] == "env_file"

    fake_env.write_text("OPENROUTER_API_KEY=sk-live-reloaded\n", encoding="utf-8")
    assert lm_factory.get_openrouter_api_key() == "sk-live-reloaded"

    # 10c. create_isolated_lm forwards `cache=use_cache` even when `base_lm` is supplied
    recorded_copy_kwargs: List[Dict[str, Any]] = []

    class _CacheSpyLM:
        def copy(self, **kwargs: Any) -> "_CacheSpyLM":
            recorded_copy_kwargs.append(dict(kwargs))
            return self

    lm_factory.create_isolated_lm(
        "openrouter/test/m",
        temperature=0.6,
        use_cache=False,
        rollout_id=3,
        base_lm=_CacheSpyLM(),  # type: ignore[arg-type]
    )
    assert recorded_copy_kwargs == [{"temperature": 0.6, "cache": False, "rollout_id": 3}]


# =============================================================================
# 11. Phase 6.3: Minor Polish & Consistency (Steerer, www URLs, Storage, Pack List & Delete Cleanup)
# =============================================================================


def test_phase6_3_minor_polish_steerer_urls_storage_and_pack_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 11a. enforce_locked_prefix strips leading spaces when model continues on same line
    stitched = enforce_locked_prefix(
        "Stop over-engineering your deploy pipeline.   Use one VPS with Docker Compose.",
        "Stop over-engineering your deploy pipeline.",
    )
    assert stitched == (
        "Stop over-engineering your deploy pipeline.\n\n"
        "Use one VPS with Docker Compose."
    )

    # 11b. Conditional URL policy detects `www.` links on X just like helpers.URL_REGEX
    x_single = get_platform_profile("x_single")
    rules_www = build_conditional_policy_lines(
        x_single, input_text="Check our docs at www.example.com/setup today."
    )
    assert any("t.co" in r for r in rules_www)
    rules_non_url = build_conditional_policy_lines(
        x_single, input_text="Check mywww.not_a_url without a boundary."
    )
    assert not any("t.co" in r for r in rules_non_url)

    # 11c. Legacy storage.load_settings validates warmth_level identically to db.py
    settings_path = tmp_path / "legacy_settings.json"
    settings_path.write_text(
        json.dumps({"warmth_level": "not_a_valid_dial"}), encoding="utf-8"
    )
    assert storage.load_settings(settings_file=str(settings_path))["warmth_level"] == ""
    settings_path.write_text(
        json.dumps({"warmth_level": "white_arabic"}), encoding="utf-8"
    )
    assert (
        storage.load_settings(settings_file=str(settings_path))["warmth_level"]
        == "white_arabic"
    )

    # 11d. extract_and_save_personal_pack enforces >=15 chars & deduplication on list[str]
    custom_dir = tmp_path / "custom_packs"
    with pytest.raises(ValueError, match="at least 3"):
        extract_and_save_personal_pack(
            pack_name="Short And Dup",
            samples_or_raw_text=[
                "too short",
                "أغلب الفرق بتضيع وقتها في تعقيد السيرفرات مع Docker Compose.",
                "أغلب الفرق بتضيع وقتها في تعقيد السيرفرات مع Docker Compose.",
                "نقلنا الشغل على VPS واحد والفاتورة نزلت 75% فوراً.",
            ],
            use_ai=False,
            custom_dir=str(custom_dir),
        )

    # 11e. delete_custom_register_pack matches mismatched filenames by internal pack.id
    #      AND cleans dangling workspace/settings references in SQLite
    db_path = tmp_path / "pack_cleanup.db"
    monkeypatch.setattr(utils, "DB_FILE", str(db_path))
    custom_dir.mkdir(parents=True, exist_ok=True)

    mismatched_pack = RegisterPack(
        id="personal_mismatched_pack",
        name="Mismatched Filename Pack",
        dialect="egyptian_colloquial",
    )
    weird_file = custom_dir / "arbitrary_filename.json"
    weird_file.write_text(
        json.dumps(mismatched_pack.model_dump(mode="json"), ensure_ascii=False),
        encoding="utf-8",
    )
    utils.upsert_workspace(
        Workspace(
            id="ws_custom_ref",
            name="Custom Ref Studio",
            active_platforms=["linkedin_post"],
            default_register_pack="personal_mismatched_pack",
        )
    )
    s = utils.load_settings()
    s["register_pack_id"] = "personal_mismatched_pack"
    utils.save_settings(s)

    assert delete_custom_register_pack("personal_mismatched_pack", custom_dir=str(custom_dir)) is True
    assert not weird_file.exists()
    ws_after = utils.get_workspace("ws_custom_ref")
    assert ws_after is not None and ws_after.default_register_pack == ""
    assert utils.load_settings()["register_pack_id"] == ""

    # 11f. Deleting a custom override of a BUNDLED pack keeps workspace/settings references intact
    bundled = get_register_pack("egyptian_tech_builder")
    assert bundled is not None
    save_custom_register_pack(
        bundled.model_copy(update={"name": "Custom Override Tech"}),
        custom_dir=str(custom_dir),
    )
    utils.upsert_workspace(
        Workspace(
            id="ws_bundled_ref",
            name="Bundled Ref Studio",
            active_platforms=["linkedin_post"],
            default_register_pack="egyptian_tech_builder",
        )
    )
    assert delete_custom_register_pack("egyptian_tech_builder", custom_dir=str(custom_dir)) is True
    # Bundled pack still exists, so reference MUST NOT be wiped
    ws_bundled_after = utils.get_workspace("ws_bundled_ref")
    assert ws_bundled_after is not None
    assert ws_bundled_after.default_register_pack == "egyptian_tech_builder"


# =============================================================================
# 12. Bundled Register Packs Audit Fixes (Glossary, Unified Anti-Bot, Drift Regex, Warmth & White Arabic)
# =============================================================================


def test_bundled_register_packs_consistency_glossary_drift_regex_warmth_and_white_arabic(
    tmp_path: Path,
) -> None:
    packs = {p.id: p for p in list_register_packs(custom_dir=str(tmp_path))}
    assert len(packs) == 5

    # 12a. All 5 packs share the exact same 18 canonical anti_bot_patterns with ZERO regex duplicates
    canonical_bots = set(packs["egyptian_tech_builder"].drift_rules.anti_bot_patterns)
    assert len(canonical_bots) == 18
    for pid, p in packs.items():
        assert set(p.drift_rules.anti_bot_patterns) == canonical_bots, pid
        for field in (
            "anti_bot_patterns",
            "formal_drift_markers",
            "over_colloquial_markers",
            "anglicism_warnings",
        ):
            items = getattr(p.drift_rules, field)
            compiled = [_compile_arabic_tolerant_pattern(it).pattern for it in items]
            assert len(compiled) == len(set(compiled)), f"Duplicate regex in {pid}.{field}"

    # 12b. Glossary false positives removed (`off` and generic `الخاص`), missing terms added
    brand = packs["egyptian_business_brand"]
    gulf = packs["gulf_tech_business"]
    lev = packs["levantine_creator"]
    tech = packs["egyptian_tech_builder"]
    white = packs["white_arabic_tech"]

    assert match_glossary_entries("We turned off the server after launch", brand.glossary) == []
    assert match_glossary_entries("We turned off the server after launch", lev.glossary) == []
    assert [e.source for e in match_glossary_entries("استخدمنا خادم افتراضي خاص للمشروع", gulf.glossary)] == ["vps"]
    assert match_glossary_entries("إطلاق المشروع الخاص بك بسرعة", gulf.glossary) == []
    assert [e.target for e in match_glossary_entries("تواصل معنا على الخاص الآن", gulf.glossary)] == ["DM"]
    assert [e.target for e in match_glossary_entries("شحن مجاني للطلبات فوق 800 جنيه", brand.glossary)] == ["التوصيل"]

    assert {"Kubernetes", "MCP", "deployment"}.issubset({g.target for g in gulf.glossary})
    assert {"SQLite WAL", "SaaS", "MCP", "PR", "deployment", "الأداء"}.issubset(
        {g.target for g in lev.glossary}
    )

    # 12c. Drift Gate `_compile_arabic_tolerant_pattern` handles trailing diacritics & `للـ` anglicisms
    pat_diac = _compile_arabic_tolerant_pattern("هل تساءلت يوماً")
    assert pat_diac.search("هل تساءلت يوماً عن السبب؟") is not None
    assert pat_diac.search("هل تساءلت يوما عن السبب؟") is not None
    assert pat_diac.search("هل تساءلت يومان عن السبب؟") is None

    dr_ang = evaluate_drift(
        "عملنا improve للـ performance عشان الـ users يشوفوا better experience",
        register_pack=tech,
    )
    assert any("للـ performance" in m for m in dr_ang.anglicism_matches)

    # 12d. Non-Egyptian packs never leak `educated_egyptian` into prompt headers or override notes
    gulf_header = format_register_pack_context(gulf, "linkedin_post").splitlines()[0]
    assert "warmth=educated_colloquial" in gulf_header
    assert "educated_egyptian" not in gulf_header

    gulf_ctx_override = build_platform_context_note(
        get_platform_profile("linkedin_post"),
        get_persona_preset("tech_practitioner"),
        language="ar",
        register_pack=gulf,
        warmth_level="warm_brand",
    )
    assert "educated_egyptian" not in gulf_ctx_override

    tech_header = format_register_pack_context(tech, "linkedin_post").splitlines()[0]
    assert "warmth=educated_egyptian" in tech_header

    # 12e. `detect_dialect_and_warmth` classifies every bundled pack's own seeds cleanly (including White Arabic!)
    white_dialect, white_warmth, _ = detect_dialect_and_warmth([s.output_text for s in white.seed_corpus])
    assert white_dialect == "professional_modern"
    assert white_warmth == "white_arabic"

    for pid in ("egyptian_tech_builder", "egyptian_business_brand", "gulf_tech_business", "levantine_creator"):
        p = packs[pid]
        det_d, _, _ = detect_dialect_and_warmth([s.output_text for s in p.seed_corpus])
        assert det_d == p.dialect, f"Misclassified {pid}: got {det_d}"


# =============================================================================
# 13. Phase 6.5: Ingest SSRF, Relative Redirects, Bounded Streaming, Markdown, GitHub & YouTube
# =============================================================================


def test_phase6_5_ingest_ssrf_redirects_streaming_markdown_github_youtube(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _public_dns(host: str, port: int):
        return [(2, 1, 6, "", ("93.184.216.34", port))]

    # 13a. IPv6 zone-ID non-public address & unparseable DNS IP fail closed
    with pytest.raises(ingest_mod.IngestError, match="non-public IP"):
        ingest_mod.validate_public_url(
            "https://scoped.unit.invalid/a",
            resolver=lambda h, p: [(10, 1, 6, "", ("fe80::1%eth0", p))],
        )
    with pytest.raises(ingest_mod.IngestError, match="unparseable IP"):
        ingest_mod.validate_public_url(
            "https://broken.unit.invalid/a",
            resolver=lambda h, p: [(2, 1, 6, "", ("not-an-ip", p))],
        )

    # 13b. Relative Location redirect resolves cleanly via urljoin & bounded streaming stops early
    visited: List[str] = []
    closed_flags: List[bool] = []

    class _StreamingResp:
        def __init__(self, status_code: int, headers: Dict[str, str], chunks: List[bytes]):
            self.status_code = status_code
            self.headers = headers
            self._chunks = chunks

        def iter_content(self, chunk_size: int = 65536):
            for c in self._chunks:
                yield c

        def close(self) -> None:
            closed_flags.append(True)

    def _redirect_get(url: str, **kwargs: Any):
        assert kwargs.get("stream") is True
        visited.append(url)
        if url.endswith("/old"):
            return _StreamingResp(302, {"Location": "/posts/new-page"}, [])
        return _StreamingResp(
            200,
            {"Content-Type": "text/plain"},
            [b"A" * 50, b"B" * 50, b"C" * 50],
        )

    status, body, _ = ingest_mod._safe_http_get(
        "https://blog.unit.invalid/old",
        max_bytes=80,
        http_get=_redirect_get,
        resolver=_public_dns,
    )
    assert status == 200
    assert visited == [
        "https://blog.unit.invalid/old",
        "https://blog.unit.invalid/posts/new-page",
    ]
    assert len(body) == 80
    assert body == ("A" * 50) + ("B" * 30)
    assert len(closed_flags) == 2

    # 13c. Too many redirects (>3) raises IngestError instead of silently returning 3xx
    with pytest.raises(ingest_mod.IngestError, match="Too many HTTP redirects"):
        ingest_mod._safe_http_get(
            "https://loop.unit.invalid/start",
            http_get=lambda u, **kw: _StreamingResp(302, {"Location": "/next"}, []),
            resolver=_public_dns,
        )

    # 13d. requests.RequestException wrapped cleanly as IngestError
    def _boom_get(url: str, **kwargs: Any):
        raise requests.ConnectionError("connection reset")

    with pytest.raises(ingest_mod.IngestError, match="HTTP request failed"):
        ingest_mod._safe_http_get(
            "https://down.unit.invalid/page",
            http_get=_boom_get,
            resolver=_public_dns,
        )

    # 13e. Markdown images stripped cleanly BEFORE links (no `!alt (url)` mangling)
    cleaned_md = ingest_mod._clean_markdown_body(
        "![Architecture diagram](https://cdn.unit.invalid/arch.png)\n\n"
        "Read [the docs](https://docs.unit.invalid/guide) now."
    )
    assert "Architecture diagram" in cleaned_md
    assert "!Architecture diagram" not in cleaned_md
    assert "cdn.unit.invalid" not in cleaned_md
    assert "the docs (https://docs.unit.invalid/guide)" in cleaned_md

    # 13f. GitHub repo returning 404 on BOTH metadata and README raises IngestError
    with pytest.raises(ingest_mod.IngestError, match="could not be fetched"):
        ingest_mod.ingest_url(
            "https://github.com/acme/nonexistent-repo",
            http_get=lambda u, **kw: SimpleNamespace(status_code=404, headers={}, content=b"{}"),
            resolver=_public_dns,
        )

    # 13g. YouTube captionTracks with nested JSON arrays parsed via raw_decode
    cap_url = "https://captions.unit.invalid/timedtext?v=abc12345678&lang=en"
    yt_html = (
        "<html><head><title>Nested Captions - YouTube</title></head><body>"
        '<script>var player = {"captionTracks":[{"name":{"runs":[{"text":"English"}]},'
        f'"languageCode":"en","baseUrl":"{cap_url}"}}]}};</script></body></html>'
    )

    def _yt_get(url: str, **kwargs: Any):
        if "timedtext" in url:
            return SimpleNamespace(
                status_code=200,
                headers={"Content-Type": "text/xml"},
                content=b"<transcript><text>Nested JSON caption works cleanly.</text></transcript>",
            )
        return SimpleNamespace(
            status_code=200,
            headers={"Content-Type": "text/html"},
            content=yt_html.encode("utf-8"),
        )

    yt_res = ingest_mod.ingest_url(
        "https://youtu.be/abc12345678",
        http_get=_yt_get,
        resolver=_public_dns,
    )
    assert "Nested JSON caption works cleanly." in yt_res.raw_text

    # 13h. Local file size checked BEFORE reading bytes in service.ingest_source_payload
    monkeypatch.setattr(utils, "DB_FILE", str(tmp_path / "ingest_size.db"))
    monkeypatch.setattr(service, "INGEST_MAX_BYTES", 32)
    big_file = tmp_path / "big.md"
    big_file.write_text("X" * 128, encoding="utf-8")
    with pytest.raises(ingest_mod.IngestError, match="exceeds"):
        service.ingest_source_payload(file_path=str(big_file))


# =============================================================================
# 14. Phase 6.5: Service Doctor Network, Usage Dict, Cascade Voice & CLI Parity
# =============================================================================


def test_phase6_5_service_doctor_network_usage_and_cascade_voice_cli_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(utils, "DB_FILE", str(tmp_path / "p65_service.db"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-p65-test")
    monkeypatch.setattr(service, "ENV_FILE", tmp_path / ".env.missing")

    # 14a. doctor_payload marks healthy=False when check_network=True and DNS fails
    monkeypatch.setattr(
        service.socket,
        "getaddrinfo",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("DNS failure")),
    )
    doc = service.doctor_payload(check_network=True)
    assert doc["core_healthy"] is True
    assert doc["checks"]["network"]["ok"] is False
    assert doc["healthy"] is False

    # 14b. generate_post_payload populates usage dict on iterator (hill_climbing / multi) path
    from post_optimizer.models import OptimizationStepResult, TokenUsage

    class _StubIterOptimizer:
        def optimize(self, idea: str):
            yield OptimizationStepResult(
                iteration=1,
                best_content="Crisp VPS post.",
                candidate_content="Crisp VPS post.",
                evaluation=EvaluationResult(
                    evaluations=[CategoryEvaluation(category="Clarity", reasoning="Good", score=8)],
                    weights=[1.0],
                ),
                is_improvement=True,
                step_usage=TokenUsage(
                    prompt_tokens=120,
                    completion_tokens=40,
                    total_tokens=160,
                    calls=1,
                    cost_usd=0.0012,
                ),
            )

    gen_payload = service.generate_post_payload(
        input_text="VPS note",
        platform_id="x_single",
        optimizer_override=_StubIterOptimizer(),
        save_run=False,
    )
    assert gen_payload["total_tokens"] == 160
    assert gen_payload["usage"]["total_tokens"] == 160
    assert gen_payload["usage"]["prompt_tokens"] == 120
    assert abs(gen_payload["usage"]["cost_usd"] - 0.0012) < 1e-8

    # 14c. cascade_repurpose_payload wires style_examples from active Register Pack into module & debug_context
    captured_casc: Dict[str, Any] = {}

    class _SpyCascade:
        last_usage = TokenUsage()

        def __call__(self, **kwargs: Any):
            captured_casc.update(kwargs)
            from post_optimizer.models import CascadeDraft

            return [
                CascadeDraft(
                    platform_id="x_single",
                    platform_label="X (Twitter) — Single Post",
                    kind="single",
                    content="VPS واحد مع Docker Compose وفّر 75%.",
                )
            ]

    casc_res = service.cascade_repurpose_payload(
        anchor_content="نقلنا الباك-إند على VPS واحد مع Docker Compose.",
        source_platform_id="linkedin_post",
        target_platform_ids=["x_single"],
        register_pack_id="egyptian_tech_builder",
        generator_lm=_IsolatedHistoryFakeLM(),  # type: ignore[arg-type]
        repurposer_module=_SpyCascade(),  # type: ignore[arg-type]
        include_debug=True,
    )
    assert len(captured_casc["style_examples"]) >= 1
    assert len(casc_res["debug_context"]["style_examples"]) >= 1

    # 14d. CLI `cascade --file` reads raw anchor post verbatim (preserves `---` multi-part slides!)
    thread_file = tmp_path / "anchor_thread.md"
    thread_file.write_text(
        "Tweet one hook line.\n---\nTweet two concrete lesson.\n---\nTweet three crisp payoff.",
        encoding="utf-8",
    )
    captured_cli_anchor: Dict[str, Any] = {}

    def _stub_cascade_payload(**kwargs: Any) -> Dict[str, Any]:
        captured_cli_anchor.update(kwargs)
        return {"drafts": [], "usage": {}}

    monkeypatch.setattr(cli, "cascade_repurpose_payload", _stub_cascade_payload)
    rc_casc = cli.main(
        [
            "cascade",
            "--source-platform",
            "x_thread",
            "--targets",
            "linkedin_post",
            "--file",
            str(thread_file),
            "--json",
        ]
    )
    assert rc_casc == 0
    assert captured_cli_anchor["anchor_content"] == [
        "Tweet one hook line.",
        "Tweet two concrete lesson.",
        "Tweet three crisp payoff.",
    ]

    # 14e. CLI `validate --warmth formal_calm --language ar --pack egyptian_tech_builder`
    capsys.readouterr()
    formal_ar = (
        "نقلنا الخادم إلى VPS واحد مع Docker Compose من أجل تقليل التكلفة، "
        "حيث أن البنية التي تعتمد على البساطة والتي تبتعد عن التعقيد توفر 75% من الفاتورة."
    )
    rc_val = cli.main(
        [
            "validate",
            "--platform",
            "linkedin_post",
            "--pack",
            "egyptian_tech_builder",
            "--warmth",
            "formal_calm",
            "--language",
            "ar",
            "--text",
            formal_ar,
            "--json",
        ]
    )
    assert rc_val == 0
    val_json = json.loads(capsys.readouterr().out)
    assert val_json["is_valid"] is True

    # 14f. CLI `ingest --ai --json` redirects noisy stdout prints to stderr
    def _noisy_ingest(**kwargs: Any) -> Dict[str, Any]:
        print("NOISY_LITELLM_LOG_LINE")
        return {
            "source_type": "markdown",
            "source_ref": "x.md",
            "title": "X",
            "summary": "Summary",
            "extracted_facts": [],
            "workspace_id": "default",
            "saved_to_vault_count": 0,
        }

    monkeypatch.setattr(cli, "ingest_source_payload", _noisy_ingest)
    md_f = tmp_path / "x.md"
    md_f.write_text("# X\nhello", encoding="utf-8")
    rc_ing = cli.main(["ingest", "--file", str(md_f), "--ai", "--json"])
    assert rc_ing == 0
    cap_ing = capsys.readouterr()
    assert json.loads(cap_ing.out)["title"] == "X"
    assert "NOISY_LITELLM_LOG_LINE" in cap_ing.err


# =============================================================================
# 15. Phase 6.5: MCP Server Robustness (Non-Dict Params, Bad Content-Length, Short Reads)
# =============================================================================


def test_phase6_5_mcp_server_robustness_and_validate_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from post_optimizer.mcp_server import (
        PostOptimizerMCPServer,
        _read_mcp_message,
        run_stdio_server,
    )

    monkeypatch.setattr(utils, "DB_FILE", str(tmp_path / "p65_mcp.db"))
    srv = PostOptimizerMCPServer()

    # 15a. Non-dict params return JSON-RPC -32602 instead of crashing with AttributeError
    resp_bad_params = srv.handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": ["not", "a", "dict"]}
    )
    assert resp_bad_params is not None
    assert resp_bad_params["error"]["code"] == -32602

    # 15b. Malformed Content-Length returns -32700 without crashing STDIO server loop
    bad_then_ping = (
        b"Content-Length: notanumber\r\n\r\n"
        b'{"jsonrpc":"2.0","id":2,"method":"ping"}\n'
    )
    out_buf = io.BytesIO()
    run_stdio_server(server=srv, in_stream=io.BytesIO(bad_then_ping), out_stream=out_buf)
    raw_out = out_buf.getvalue().decode("utf-8")
    assert '"code": -32700' in raw_out
    assert '"id": 2' in raw_out

    # 15c. Partial pipe reads are reassembled cleanly by `_read_mcp_message`
    payload_bytes = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
    lsp_frame = f"Content-Length: {len(payload_bytes)}\r\n\r\n".encode("ascii") + payload_bytes

    class _ShortReadStream:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def readline(self) -> bytes:
            return self._buf.readline()

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(min(n, 3) if n > 0 else n)

    got = _read_mcp_message(_ShortReadStream(lsp_frame))  # type: ignore[arg-type]
    assert got is not None
    assert got[1] == "lsp"
    assert json.loads(got[0].decode("utf-8"))["id"] == 7

    # 15d. MCP `validate_post` accepts `warmth_level` and `language`
    formal_ar = (
        "نقلنا الخادم إلى VPS واحد مع Docker Compose من أجل تقليل التكلفة، "
        "حيث أن البنية التي تعتمد على البساطة والتي تبتعد عن التعقيد توفر 75% من الفاتورة."
    )
    val_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "validate_post",
                "arguments": {
                    "content": formal_ar,
                    "platform_id": "linkedin_post",
                    "register_pack_id": "egyptian_tech_builder",
                    "warmth_level": "formal_calm",
                    "language": "ar",
                },
            },
        }
    )
    assert val_resp is not None
    assert val_resp["result"]["isError"] is False
    assert val_resp["result"]["structuredContent"]["is_valid"] is True


# =============================================================================
# 16. Phase 6.5: UI No `load_dotenv` Shadowing & Workspace Switch Resets Warmth Dial
# =============================================================================


def test_phase6_5_ui_no_dotenv_shadowing_and_workspace_switch_resets_warmth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from post_optimizer.ui import session_state_manager as ssm_mod

    # 16a. `ui/app.py` must NOT call `load_dotenv` (which would shadow live `.env` reloads)
    app_src = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "post_optimizer"
        / "ui"
        / "app.py"
    ).read_text(encoding="utf-8")
    assert "load_dotenv(" not in app_src

    # 16b. Switching workspace resets stale warmth_level and slider widget state
    class _FakeState(dict):
        def __getattr__(self, key: str) -> Any:
            try:
                return self[key]
            except KeyError as exc:
                raise AttributeError(key) from exc

        def __setattr__(self, key: str, value: Any) -> None:
            self[key] = value

    fake_state = _FakeState(
        {
            "platform_id": "linkedin_post",
            "warmth_level": "formal_calm",
            "warmth_register_dial_slider": "formal_calm",
        }
    )
    monkeypatch.setattr(ssm_mod.st, "session_state", fake_state)
    ssm_mod.SessionStateManager.apply_workspace_switch(
        workspace=Workspace(
            id="brand_x",
            name="Brand X",
            active_platforms=["instagram_post"],
            default_persona="business_sales",
            default_dialect="egyptian_colloquial",
            default_register_pack="egyptian_business_brand",
        ),
        platform_categories={},
        input_history=[],
        optimization_history=[],
        fact_vault_entries=[],
        glossary_entries=[],
    )
    assert fake_state["warmth_level"] == ""
    assert fake_state["warmth_register_dial_slider"] == ""
