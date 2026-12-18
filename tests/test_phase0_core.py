"""Offline Phase 0 regression tests for text helpers, PostValidator, DSPy modules, and optimizers."""

from typing import Any, List

import dspy
import pytest

from post_optimizer.core.dspy_modules import (
    CascadeRepurposerModule,
    ContentRouterModule,
    ParallelAngleExplorerModule,
    PostValidator,
    SurgicalTweetRefinerModule,
    ThreadDrafterModule,
    ThreadEvaluatorModule,
    TweetEvaluatorModule,
    TweetGeneratorModule,
)
from post_optimizer.core.hill_climbing import (
    HillClimbingOptimizer,
    SurgicalThreadOptimizer,
)
from post_optimizer.helpers import (
    clean_tweet_text,
    is_rtl_text,
    parse_style_examples_text,
    render_word_diff_html,
    strip_leading_numbering,
    tweet_effective_length,
)
from post_optimizer.models import (
    CategoryConfig,
    CategoryEvaluation,
    EvaluationResult,
    ThreadBeat,
)
from post_optimizer.platforms import get_persona_preset, get_platform_profile


def _fake_url(path: str = "demo/path") -> str:
    return "https" + "://unit.invalid/" + path


class RecordingLM(dspy.BaseLM):
    """Offline stub LM that records temperature and rollout_id without making network calls."""

    def __init__(self, temperature: float = 0.7, rollout_id: int = 0):
        super().__init__(
            model="stub/model", temperature=temperature, rollout_id=rollout_id
        )
        self.recorded_copies: List[dict] = []

    def copy(self, **kwargs: Any) -> "RecordingLM":
        merged = {**self.kwargs, **kwargs}
        self.recorded_copies.append(dict(merged))
        child = RecordingLM(
            temperature=merged.get("temperature", 0.7),
            rollout_id=merged.get("rollout_id", 0),
        )
        child.recorded_copies = self.recorded_copies
        return child

    def forward(self, prompt=None, messages=None, **kwargs):
        raise AssertionError("Stub RecordingLM.forward should not hit network")


# =============================================================================
# 1. Text Helper Regression Tests
# =============================================================================


def test_parse_style_examples_keeps_multi_paragraph_posts_intact() -> None:
    linkedin_post = (
        "Most engineers overcomplicate deploys.\n\n"
        "Here is what actually works:\nOne VPS + Docker Compose.\n\n"
        "Scale when you have traffic."
    )
    assert parse_style_examples_text(linkedin_post) == [linkedin_post]

    two_posts = (
        f"{linkedin_post}\n\n---\n\nSecond post paragraph 1.\n\nSecond post paragraph 2."
    )
    parsed = parse_style_examples_text(two_posts)
    assert len(parsed) == 2
    assert "Most engineers" in parsed[0] and "Scale when you have traffic." in parsed[0]
    assert (
        "Second post paragraph 1." in parsed[1]
        and "Second post paragraph 2." in parsed[1]
    )


def test_is_rtl_text_uses_alphabetic_ratio() -> None:
    english_with_one_arabic_word = (
        "Building scalable distributed systems in Python requires careful attention "
        "to observability, retries, idempotency, and graceful degradation. مرحبا team!"
    )
    assert is_rtl_text(english_with_one_arabic_word) is False
    assert (
        is_rtl_text("اختبار حقيقي لمنشور عربي متكامل على منصة لينكدإن مع Docker.") is True
    )
    assert is_rtl_text("12345 !!!") is False


def test_clean_tweet_text_preserves_inner_quotes() -> None:
    assert clean_tweet_text('"Hello" and "World"') == '"Hello" and "World"'
    assert clean_tweet_text('"A single wrapped post."') == "A single wrapped post."
    assert clean_tweet_text("'Single quoted post'") == "Single quoted post"


def test_strip_leading_numbering_protects_numbered_lists() -> None:
    assert strip_leading_numbering("1/5 Hook line here") == "Hook line here"
    assert strip_leading_numbering("Slide 2: Core insight") == "Core insight"
    numbered_list = "1. First step\n2. Second step\n3. Third step"
    assert strip_leading_numbering(numbered_list) == numbered_list


def test_render_word_diff_html_preserves_newlines_and_escapes() -> None:
    diff_html = render_word_diff_html(
        "Line 1 <tag>\n\nLine 2 old",
        "Line 1 <tag>\n\nLine 2 new",
    )
    assert "\n\n" in diff_html
    assert "&lt;tag&gt;" in diff_html
    assert '<span class="diff-del">old</span>' in diff_html
    assert '<span class="diff-add">new</span>' in diff_html


def test_tweet_effective_length_urls_punctuation_and_emojis() -> None:
    long_url = _fake_url("very/long/path/with/query?param=1234567890")
    # Trailing '.' should count as 1 extra char outside the 23-char t.co URL
    text = f"Check {long_url}."
    assert tweet_effective_length(text, counts_urls_as_23=True) == len("Check ") + 23 + 1
    # Emojis count as 2 chars on X, Arabic chars count as 1
    assert tweet_effective_length("🚀🔥", counts_urls_as_23=True) == 4
    assert tweet_effective_length("مرحبا", counts_urls_as_23=True) == 5
    # Non-X platforms count raw length
    assert tweet_effective_length(text, counts_urls_as_23=False) == len(text)


# =============================================================================
# 2. PostValidator Hard Gate (50+ Adversarial & Boundary Cases)
# =============================================================================


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "   \n\t  ",
        "Here is your improved tweet:\nShip small.",
        "Here's your post:\nUse Docker.",
        "Here is a draft for you:\nTest.",
        "Here's a better version:\nTest.",
        "Sure! Here you go:\nTest.",
        "Sure, here is the rewrite:\nTest.",
        "Certainly! Here is your post:\nTest.",
        "Certainly, here is a clean version:\nTest.",
        "Of course! Here is the tweet:\nTest.",
        "Tweet: Stop over-engineering.",
        "Post: Stop over-engineering.",
        "Caption: Fresh coffee daily.",
        "إليك المنشور المقترح:\nمحتوى رائع.",
        "إليك التغريدة:\nمحتوى رائع.",
        "إليك الثريد:\nمحتوى رائع.",
        "تفضل المنشور:\nمحتوى رائع.",
        "تفضل التغريدة:\nمحتوى رائع.",
        "بالتأكيد! إليك المنشور:\nمحتوى رائع.",
        "بالتأكيد، إليك النص:\nمحتوى رائع.",
        "a" * 281,
        "a" * 350,
        "🚀" * 141,  # 282 weighted chars on X
        "🔥" * 150,  # 300 weighted chars on X
        "x" * 258 + " " + _fake_url("abc"),  # 258 + 1 + 23 = 282 > 280
        "x" * 259 + " " + _fake_url("a") + ".",  # 259 + 1 + 23 + 1 = 284 > 280
        "م" * 281,
        "Hello " + "🚀" * 138,  # 6 + 276 = 282 > 280
        "a" * 260 + " www." + "unit.invalid/test",  # 260 + 1 + 23 = 284 > 280
    ],
)
def test_post_validator_rejects_invalid_x_single(bad_text: str) -> None:
    prof = get_platform_profile("x_single")
    res = PostValidator.validate_single(bad_text, platform=prof)
    assert res.is_valid is False
    assert len(res.errors) >= 1


@pytest.mark.parametrize(
    "good_text",
    [
        "Ship boring infrastructure first.",
        "a" * 280,
        "🚀" * 140,  # Exactly 280 weighted chars
        "Read this: " + _fake_url("a" * 200),  # 11 + 23 = 34 <= 280
        "م" * 280,
        "1. First rule\n2. Second rule\n3. Ship fast.",
        '"Boring tech" beats "hype" every time.',
        "Check " + _fake_url("a") + " and " + _fake_url("b") + ".",
        "One VPS + Docker Compose cuts cloud bills by 80%.",
        "محتوى تقني عربي مباشر بدون حشو أو كليشيهات.",
    ],
)
def test_post_validator_accepts_valid_x_single(good_text: str) -> None:
    prof = get_platform_profile("x_single")
    res = PostValidator.validate_single(good_text, platform=prof)
    assert res.is_valid is True
    assert res.errors == []


@pytest.mark.parametrize(
    "platform_id,text,expect_valid,expect_warning",
    [
        ("linkedin_post", "a" * 210 + "\n\nBody paragraph.", True, False),
        ("linkedin_post", "a" * 211 + "\n\nBody paragraph.", True, True),
        ("linkedin_post", "a" * 3001, False, True),
        ("instagram_post", "a" * 125 + "\n\nMore details.", True, False),
        ("instagram_post", "a" * 126 + "\n\nMore details.", True, True),
        ("instagram_post", "a" * 2201, False, True),
        ("facebook_post", "a" * 240 + "\n\nBody.", True, False),
        ("facebook_post", "a" * 241 + "\n\nBody.", True, True),
        ("facebook_post", "Here is your post:\nShort.", False, False),
        ("instagram_carousel", "Slide text " * 10, True, False),
        ("instagram_carousel", "x" * 221, False, False),
    ],
)
def test_post_validator_multi_platform_limits_and_unified_fold(
    platform_id: str, text: str, expect_valid: bool, expect_warning: bool
) -> None:
    prof = get_platform_profile(platform_id)
    res = PostValidator.validate_single(text, platform=prof)
    assert res.is_valid is expect_valid
    assert (len(res.warnings) > 0) is expect_warning


def test_post_validator_multi_respects_x_thread_tco_urls_and_carousel_limits() -> None:
    x_thread = get_platform_profile("x_thread")
    long_url = _fake_url("a" * 300)
    res_ok = PostValidator.validate_multi(
        [f"Hook with link {long_url}", "Payoff tweet."],
        platform=x_thread,
        expected_count=2,
        custom_max_chars=273,
    )
    assert res_ok.is_valid is True

    res_too_short = PostValidator.validate_multi(
        ["Only one tweet"], platform=x_thread, expected_count=2
    )
    assert res_too_short.is_valid is False

    ig_carousel = get_platform_profile("instagram_carousel")
    res_slide_over = PostValidator.validate_multi(
        ["Cover slide", "x" * 221], platform=ig_carousel, expected_count=2
    )
    assert res_slide_over.is_valid is False


# =============================================================================
# 3. ParallelAngleExplorer: Full Multi-Line Preservation & Context Passing
# =============================================================================


def test_parallel_angle_explorer_preserves_multiline_drafts_and_context() -> None:
    explorer = ParallelAngleExplorerModule(angles=["Angle A", "Angle B"])
    linkedin = get_platform_profile("linkedin_post")

    multiline_a = (
        "Hook line A.\n\n"
        "Paragraph 2 with concrete numbers: 80% less cost.\n\n"
        "Closing question?"
    )
    multiline_b = "1. First lesson\n2. Second lesson\n\nParagraph 3 takeaway."

    draft_responses = iter(
        [
            dspy.Prediction(improved_tweet=multiline_a),
            dspy.Prediction(improved_tweet=multiline_b),
        ]
    )
    captured_synth_kwargs: dict = {}

    def fake_drafter(**kwargs):
        return next(draft_responses)

    def fake_synth(**kwargs):
        captured_synth_kwargs.update(kwargs)
        return dspy.Prediction(improved_tweet=multiline_a)

    explorer.angle_drafter = fake_drafter  # type: ignore[assignment]
    explorer.synthesizer = fake_synth  # type: ignore[assignment]

    best, meta = explorer(
        input_text="VPS vs K8s",
        categories=[CategoryConfig(name="Hook", weight=2.0)],
        platform_context="Target Platform: LinkedIn — Post\nOutput Language: English",
        max_chars=linkedin.max_chars,
        counts_urls_as_23=False,
        platform=linkedin,
        strip_numbering=False,
    )

    # Full multi-line drafts must arrive intact in AngleSynthesis (not truncated to line 1!)
    assert (
        "Paragraph 2 with concrete numbers" in captured_synth_kwargs["candidate_drafts"]
    )
    assert (
        "1. First lesson\n2. Second lesson" in captured_synth_kwargs["candidate_drafts"]
    )
    assert "LinkedIn" in captured_synth_kwargs["style_examples"]
    assert best == multiline_a
    assert len(meta) == 2


def test_parallel_angle_explorer_falls_back_when_synthesis_overflows() -> None:
    explorer = ParallelAngleExplorerModule(angles=["Angle A", "Angle B"])
    x_single = get_platform_profile("x_single")

    responses = iter(
        [
            dspy.Prediction(improved_tweet="Short punchy valid tweet."),
            dspy.Prediction(improved_tweet="Another crisp valid tweet."),
        ]
    )
    explorer.angle_drafter = lambda **kw: next(responses)  # type: ignore[assignment]
    explorer.synthesizer = lambda **kw: dspy.Prediction(improved_tweet="x" * 350)  # type: ignore[assignment]

    best, _ = explorer(
        input_text="VPS",
        categories=[CategoryConfig(name="Clarity", weight=1.0)],
        max_chars=280,
        counts_urls_as_23=True,
        platform=x_single,
    )
    assert best == "Short punchy valid tweet."


# =============================================================================
# 4. Deterministic Repair Loop (No dspy.Refine): Preserves Temp & Rejects Invalid
# =============================================================================


def test_tweet_generator_preserves_adaptive_temp_and_repairs_overflow() -> None:
    gen = TweetGeneratorModule(
        refine_attempts=3, platform=get_platform_profile("x_single")
    )
    stub_lm = RecordingLM(temperature=0.8, rollout_id=20)
    seen_failures: List[str] = []
    outputs = iter(["x" * 310, "Concise valid tweet under 280 chars."])

    def fake_base(**kwargs):
        seen_failures.append(kwargs["failed_attempts"])
        return dspy.Prediction(improved_tweet=next(outputs))

    gen.base_generate = fake_base  # type: ignore[assignment]

    with dspy.context(lm=stub_lm):
        result = gen(
            input_text="Docker Compose beats K8s for small apps.",
            categories=[CategoryConfig(name="Clarity", weight=1.0)],
        )

    assert result == "Concise valid tweet under 280 chars."
    assert len(stub_lm.recorded_copies) == 1
    # Must preserve caller's adaptive temp (0.8), NEVER force 1.0 like dspy.Refine
    assert stub_lm.recorded_copies[0]["temperature"] == 0.8
    assert stub_lm.recorded_copies[0]["rollout_id"] == 21
    assert "310/280" in seen_failures[1]


def test_tweet_generator_raises_if_all_attempts_violate_hard_limit() -> None:
    gen = TweetGeneratorModule(
        refine_attempts=2, platform=get_platform_profile("x_single")
    )
    gen.base_generate = lambda **kw: dspy.Prediction(improved_tweet="x" * 320)  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="failed platform constraints"):
        gen(
            input_text="Test",
            categories=[CategoryConfig(name="Clarity", weight=1.0)],
        )


def test_thread_drafter_and_surgical_refiner_respect_x_tco_urls() -> None:
    x_thread = get_platform_profile("x_thread")
    long_url = _fake_url("z" * 280)

    drafter = ThreadDrafterModule(refine_attempts=2, platform=x_thread)
    drafter.base_draft = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        tweets=[f"Hook {long_url}", "Payoff line."]
    )
    beats = [
        ThreadBeat(index=0, role="hook", key_point="Hook", transition_goal="Next"),
        ThreadBeat(index=1, role="payoff", key_point="Payoff", transition_goal="Done"),
    ]
    drafted = drafter(input_text="Idea", beats=beats, max_chars=273)
    assert len(drafted) == 2

    refiner = SurgicalTweetRefinerModule(refine_attempts=2, platform=x_thread)
    refiner.base_refine = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        refined_tweet=f"Sharper hook {long_url}"
    )
    refined = refiner(
        original_text="Idea",
        beat=beats[0],
        prev_tweet="(START)",
        target_tweet="Old",
        next_tweet="Payoff line.",
        critique="Tighten hook",
        max_chars=273,
    )
    assert refined.startswith("Sharper hook ")


# =============================================================================
# 5. Evaluators (Platform Context + Name Alignment), Router, Cascade, Optimizers
# =============================================================================


def test_evaluator_receives_platform_context_and_aligns_reordered_categories() -> None:
    ev_mod = TweetEvaluatorModule(max_retries=0)
    captured: dict = {}

    def fake_eval(**kwargs):
        captured.update(kwargs)
        # Deliberately return categories in REVERSE order!
        return dspy.Prediction(
            evaluations=[
                CategoryEvaluation(category="Clarity", reasoning="Clear", score=5),
                CategoryEvaluation(
                    category="Hook Strength", reasoning="Strong", score=9
                ),
            ]
        )

    ev_mod.evaluate = fake_eval  # type: ignore[assignment]
    cats = [
        CategoryConfig(name="Hook Strength", weight=3.0),
        CategoryConfig(name="Clarity", weight=1.0),
    ]
    res = ev_mod(
        tweet_text="Sharp hook.",
        categories=cats,
        original_text="Idea",
        platform_context="Target Platform: LinkedIn — Post\nOutput Language: Arabic",
    )
    assert "LinkedIn" in captured["platform_context"]
    assert res.evaluations[0].category == "Hook Strength"
    assert res.evaluations[0].score == 9
    assert res.evaluations[1].category == "Clarity"
    assert res.evaluations[1].score == 5
    # Weighted score: (9*3 + 5*1) / 4 = 8.0 (NOT misaligned (5*3 + 9*1)/4 = 6.0!)
    assert res.weighted_score() == pytest.approx(8.0)


def test_evaluation_result_uses_standard_pydantic_equality() -> None:
    e1 = EvaluationResult(
        evaluations=[
            CategoryEvaluation(category="A", reasoning="r1", score=9),
            CategoryEvaluation(category="B", reasoning="r2", score=5),
        ],
        weights=[1.0, 1.0],
    )
    e2 = EvaluationResult(
        evaluations=[
            CategoryEvaluation(category="A", reasoning="r1", score=7),
            CategoryEvaluation(category="B", reasoning="r2", score=7),
        ],
        weights=[1.0, 1.0],
    )
    assert e1.weighted_score() == e2.weighted_score()
    assert e1 != e2


def test_content_router_normalizes_noisy_platform_ids() -> None:
    router = ContentRouterModule()
    router.route = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        recommended_anchor="`linkedin_post`: LinkedIn — Post",
        recommended_cascade=[
            "'x_single' (short)",
            "instagram_carousel: Slides",
            "linkedin_post",
        ],
        suggested_parts=4,
        reasoning="Deep technical breakdown fits LinkedIn.",
    )
    rec = router(
        input_text="Deep dive",
        active_platform_ids=["x_single", "linkedin_post", "instagram_carousel"],
        persona=get_persona_preset("tech_practitioner"),
    )
    assert rec.recommended_anchor == "linkedin_post"
    assert rec.recommended_cascade == ["x_single", "instagram_carousel"]
    assert rec.suggested_parts == 4


def test_cascade_repurposer_surfaces_errors_and_enforces_hard_gate() -> None:
    repurposer = CascadeRepurposerModule(repair_attempts=1)

    def fake_single(**kwargs):
        if "LinkedIn" in kwargs["platform_rules"]:
            raise RuntimeError("429 Rate Limit")
        # Return overflowing X post even on repair
        return dspy.Prediction(adapted_content="x" * 350, visual_suggestion="")

    repurposer.single_adapter = fake_single  # type: ignore[assignment]

    drafts = repurposer(
        original_concept="VPS lesson",
        source_platform=get_platform_profile("facebook_post"),
        anchor_content="Boring infra wins.",
        target_platform_ids=["linkedin_post", "x_single"],
        persona=get_persona_preset("tech_practitioner"),
        language="en",
    )
    assert len(drafts) == 2
    by_pid = {d.platform_id: d for d in drafts}
    assert by_pid["linkedin_post"].error is not None
    assert "429" in by_pid["linkedin_post"].error
    assert by_pid["x_single"].error is not None
    assert "Constraint validation failed" in by_pid["x_single"].error
    assert by_pid["x_single"].content == ""


def test_hill_climbing_hard_gate_non_overlapping_rollouts_and_fatal_stop() -> None:
    x_single = get_platform_profile("x_single")
    gen = TweetGeneratorModule(refine_attempts=1, platform=x_single)
    ev = TweetEvaluatorModule(max_retries=0)
    stub_gen_lm = RecordingLM(temperature=0.7, rollout_id=0)
    stub_eval_lm = RecordingLM(temperature=0.0, rollout_id=0)

    def fail_401(**kwargs):
        raise RuntimeError("401 Unauthorized: invalid API key")

    gen.base_generate = fail_401  # type: ignore[assignment]
    ev.evaluate = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        evaluations=[CategoryEvaluation(category="Clarity", reasoning="ok", score=7)]
    )

    opt = HillClimbingOptimizer(
        generator=gen,
        evaluator=ev,
        categories=[CategoryConfig(name="Clarity", weight=1.0)],
        generator_lm=stub_gen_lm,
        evaluator_lm=stub_eval_lm,
        platform=x_single,
        platform_context="Target Platform: X",
        max_iterations=5,
        patience=5,
        run_seed=2,
        enable_streaming=False,
        polish_draft=True,
    )

    steps = list(opt.optimize("Initial valid tweet under 280 chars."))
    # Step 0 = baseline, Step 1 = fatal 401 error -> stops immediately (NOT 5 iterations!)
    assert len(steps) == 2
    assert steps[0].is_baseline is True
    assert steps[1].error is not None and "401" in steps[1].error
    # Check non-overlapping rollout_id spacing: run_seed=2, iter=1 -> 20010
    assert stub_gen_lm.recorded_copies[0]["rollout_id"] == 20010


def test_surgical_thread_optimizer_aligns_short_draft_payoff_and_surfaces_hook_error() -> None:
    x_thread = get_platform_profile("x_thread")

    class StubOutliner(dspy.Module):
        def __init__(self):
            super().__init__()
            self.last_usage = None

        def forward(self, **kwargs):
            return [
                ThreadBeat(index=0, role="hook", key_point="H", transition_goal="N"),
                ThreadBeat(index=1, role="body", key_point="B1", transition_goal="N"),
                ThreadBeat(index=2, role="body", key_point="B2", transition_goal="N"),
                ThreadBeat(index=3, role="payoff", key_point="P", transition_goal="End"),
            ]

    drafter = ThreadDrafterModule(refine_attempts=1, platform=x_thread)
    drafter.base_draft = lambda **kw: dspy.Prediction(tweets=["Tweet 1", "Tweet 2"])  # type: ignore[assignment]

    refiner = SurgicalTweetRefinerModule(refine_attempts=1, platform=x_thread)
    refiner.base_refine = lambda **kw: dspy.Prediction(refined_tweet="Better Tweet 2")  # type: ignore[assignment]

    evaluator = ThreadEvaluatorModule(max_retries=0)
    eval_scores = iter([6, 8])
    evaluator.evaluate = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        evaluations=[
            CategoryEvaluation(
                category="Hook Strength", reasoning="ok", score=next(eval_scores)
            )
        ],
        weakest_tweet_index=1,
        weakest_tweet_critique="Sharpen payoff",
    )

    failing_explorer = ParallelAngleExplorerModule()
    failing_explorer.forward = lambda **kw: (_ for _ in ()).throw(  # type: ignore[assignment]
        RuntimeError("angle boom")
    )

    statuses: List[str] = []
    opt = SurgicalThreadOptimizer(
        outliner=StubOutliner(),  # type: ignore[arg-type]
        drafter=drafter,
        refiner=refiner,
        evaluator=evaluator,
        categories=[CategoryConfig(name="Hook Strength", weight=1.0)],
        generator_lm=RecordingLM(),
        evaluator_lm=RecordingLM(temperature=0.0),
        platform=x_thread,
        platform_context="Target Platform: X Thread",
        angle_explorer=failing_explorer,
        target_length=4,
        max_iterations=1,
        patience=2,
        enable_streaming=False,
        on_status=statuses.append,
    )

    steps = list(opt.optimize("Topic"))
    assert any("hook exploration skipped" in s.lower() for s in statuses)
    assert steps[0].generator_inputs["beats"][-1]["role"] == "payoff"
    assert steps[1].is_improvement is True
    assert steps[1].best_content == ["Tweet 1", "Better Tweet 2"]
