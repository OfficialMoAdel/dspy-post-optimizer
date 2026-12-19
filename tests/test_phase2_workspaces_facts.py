"""Offline Phase 2.2 verification tests:
- Multi-brand Workspace isolation (platforms, persona, dialect, rubrics, runs, voice profiles, Fact Vault)
- Fact Vault grounding injection into Single, Pairwise, Steering, and Cascade paths
- Deterministic PostValidator blocking of banned_phrases (English & Arabic, single & multi)
- AI-Slop Visual Highlighter detection and XSS-safe HTML rendering (Arabic & English)
- Streamlit AppTest for Workspace creation/switching, Fact Vault UI, and AI-Slop highlights in Preview
"""

from pathlib import Path
from typing import Any, Dict, List

import dspy
import pytest
from streamlit.testing.v1 import AppTest

from post_optimizer import utils
from post_optimizer.constants import DEFAULT_WORKSPACE_ID
from post_optimizer.core.angles import (
    PairwiseJudgeModule,
    PairwiseTournamentOptimizer,
    ParallelAngleExplorerModule,
)
from post_optimizer.core.cascade import CascadeRepurposerModule
from post_optimizer.core.evaluator import TweetEvaluatorModule
from post_optimizer.core.gepa_trainer import get_profile_path
from post_optimizer.core.single_generator import TweetGeneratorModule
from post_optimizer.core.steerer import SurgicalPostSteererModule
from post_optimizer.core.validators import PostValidator
from post_optimizer.helpers import (
    detect_ai_slop,
    find_banned_phrases,
    format_fact_vault_for_prompt,
    parse_banned_phrases_text,
    render_ai_slop_highlighted_html,
    slugify_workspace_id,
)
from post_optimizer.models import (
    CategoryConfig,
    CategoryEvaluation,
    FactVaultEntry,
    Workspace,
)
from post_optimizer.platforms import (
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
)

APP_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py"
)


class StubLM(dspy.BaseLM):
    def __init__(self, temperature: float = 0.7, rollout_id: int = 0):
        super().__init__(
            model="openrouter/stub/model", temperature=temperature, rollout_id=rollout_id
        )
        self.history: List[dict] = []

    def copy(self, **kwargs: Any) -> "StubLM":
        merged = {**self.kwargs, **kwargs}
        return StubLM(
            temperature=merged.get("temperature", 0.7),
            rollout_id=merged.get("rollout_id", 0),
        )

    def forward(self, prompt=None, messages=None, **kwargs):
        raise AssertionError("StubLM should never call network")


# =============================================================================
# 1. Fact Vault Grounding & Deterministic Banned-Phrase Blocking in PostValidator
# =============================================================================


def test_fact_vault_formatting_and_banned_phrase_parsing() -> None:
    parsed = parse_banned_phrases_text("إطلاق العنان، game-changer, delve\nثورة حقيقية, DELVE")
    assert parsed == ["إطلاق العنان", "game-changer", "delve", "ثورة حقيقية"]

    entries = [
        FactVaultEntry(
            workspace_id="brand_a",
            category="Pricing & Offers",
            content="Pro plan is $19/month with a 14-day free trial.",
            banned_phrases=["game-changer", "إطلاق العنان"],
        ),
        FactVaultEntry(
            workspace_id="brand_a",
            category="Links & Contacts / DM",
            content="Reply 'DEMO' or DM us for onboarding.",
            banned_phrases=["delve", "GAME-CHANGER"],
        ),
    ]
    prompt_block, banned = format_fact_vault_for_prompt(entries)
    assert "Verified Brand Facts" in prompt_block
    assert "$19/month" in prompt_block
    assert "Reply 'DEMO'" in prompt_block
    assert "STRICTLY BANNED PHRASES" in prompt_block
    assert banned == ["game-changer", "إطلاق العنان", "delve"]

    ctx = build_platform_context_note(
        get_platform_profile("linkedin_post"),
        get_persona_preset("business_sales"),
        language="ar",
        arabic_dialect="egyptian_colloquial",
        fact_vault_text=prompt_block,
    )
    assert "$19/month" in ctx
    assert "STRICTLY BANNED PHRASES" in ctx


@pytest.mark.parametrize(
    "text,banned,expect_valid",
    [
        ("This new launch is a real game-changer for teams.", ["game-changer"], False),
        ("Let us DELVE into the architecture.", ["delve"], False),
        ("حان وقت إطلاق العنان لإبداعك اليوم!", ["إطلاق العنان"], False),
        ("نقدم لك نقلة نوعية في إدارة المتاجر.", ["نقلة نوعية"], False),
        ("A grounded release: 2x faster deploys on one VPS.", ["game-changer", "delve"], True),
        ("شحن خلال 48 ساعة داخل القاهرة بسعر واضح.", ["إطلاق العنان", "نقلة نوعية"], True),
    ],
)
def test_post_validator_blocks_fact_vault_banned_phrases_deterministically(
    text: str, banned: List[str], expect_valid: bool
) -> None:
    prof = get_platform_profile("linkedin_post")
    res = PostValidator.validate_single(text, platform=prof, banned_phrases=banned)
    assert res.is_valid is expect_valid
    if not expect_valid:
        assert any("banned phrase" in err.lower() for err in res.errors)

    # Multi-part validation must also reject if ANY slide/tweet contains a banned phrase
    multi_res = PostValidator.validate_multi(
        ["Clean opening slide", text],
        platform=get_platform_profile("instagram_carousel"),
        banned_phrases=banned,
    )
    assert multi_res.is_valid is expect_valid


def test_banned_phrases_enforced_across_generator_pairwise_steerer_and_cascade() -> None:
    x_single = get_platform_profile("x_single")
    banned = ["game-changer", "إطلاق العنان"]

    # 1. TweetGeneratorModule repairs when attempt 1 uses a banned phrase
    gen = TweetGeneratorModule(refine_attempts=2, platform=x_single)
    outputs = iter(
        [
            "Docker Compose is a game-changer for indie devs.",
            "Docker Compose cuts deploy overhead for indie devs.",
        ]
    )
    seen_failures: List[str] = []

    def fake_gen(**kw):
        seen_failures.append(kw["failed_attempts"])
        return dspy.Prediction(improved_tweet=next(outputs))

    gen.base_generate = fake_gen  # type: ignore[assignment]
    result = gen(
        input_text="Docker Compose",
        categories=[CategoryConfig(name="Clarity", weight=1.0)],
        banned_phrases=banned,
    )
    assert result == "Docker Compose cuts deploy overhead for indie devs."
    assert "game-changer" in seen_failures[1]

    # 2. PairwiseTournamentOptimizer blocks banned-phrase candidates and repairs/excludes them
    explorer = ParallelAngleExplorerModule(angles=["Angle 1", "Angle 2"])
    judge = PairwiseJudgeModule()
    evaluator = TweetEvaluatorModule(max_retries=0)
    # Angle 1 fails banned phrase twice; Angle 2 succeeds cleanly
    angle_outputs = iter(
        [
            dspy.Prediction(improved_tweet="هذا المنتج يمثل إطلاق العنان للقوة."),
            dspy.Prediction(improved_tweet="ما زال يحتوي إطلاق العنان أيضاً."),
            dspy.Prediction(improved_tweet="سيرفر واحد مع Docker يوفر 75% من التكلفة."),
        ]
    )
    explorer.angle_drafter = lambda **kw: next(angle_outputs)  # type: ignore[assignment]
    evaluator.evaluate = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        evaluations=[CategoryEvaluation(category="Clarity", reasoning="ok", score=9)]
    )
    pw = PairwiseTournamentOptimizer(
        angle_explorer=explorer,
        pairwise_judge=judge,
        evaluator=evaluator,
        categories=[CategoryConfig(name="Clarity", weight=1.0)],
        generator_lm=StubLM(),
        evaluator_lm=StubLM(temperature=0.0),
        platform=x_single,
        banned_phrases=banned,
    )
    pw_res = pw.run("VPS savings")
    assert not find_banned_phrases(pw_res.best_content, banned)
    assert "75%" in pw_res.best_content

    # 3. CascadeRepurposerModule injects Fact Vault into platform_rules AND blocks banned phrases
    repurposer = CascadeRepurposerModule(repair_attempts=1)
    captured_rules: List[str] = []

    def fake_cascade_single(**kw):
        captured_rules.append(kw["platform_rules"])
        # Always emit banned phrase -> must be rejected with explicit error
        return dspy.Prediction(
            adapted_content="Our coffee is a game-changer in Cairo!",
            visual_suggestion="",
        )

    repurposer.single_adapter = fake_cascade_single  # type: ignore[assignment]
    drafts = repurposer(
        original_concept="Cold brew",
        source_platform=get_platform_profile("facebook_post"),
        anchor_content="Fresh cold brew daily.",
        target_platform_ids=["instagram_post"],
        persona=get_persona_preset("business_sales"),
        fact_vault_text="Verified Brand Facts:\n- [Pricing]: 95 EGP",
        banned_phrases=banned,
    )
    assert any("95 EGP" in r for r in captured_rules)
    assert drafts[0].error is not None
    assert "banned phrase" in drafts[0].error.lower()
    assert drafts[0].content == ""

    # 4. SurgicalPostSteererModule blocks banned phrases even with Lock Hook
    steerer = SurgicalPostSteererModule(platform=x_single, repair_attempts=1)
    steerer.steer = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        steered_post="Locked Hook.\n\nThis body is a game-changer."
    )
    with pytest.raises(RuntimeError, match="banned phrase"):
        steerer(
            original_concept="Idea",
            current_post="Locked Hook.\n\nOld body.",
            steering_instruction="Tighten body",
            locked_prefix="Locked Hook.",
            banned_phrases=banned,
        )


# =============================================================================
# 2. AI-Slop Visual Highlighter (Arabic & English + XSS Safety)
# =============================================================================


def test_ai_slop_visual_highlighter_arabic_english_and_xss_safe() -> None:
    ar_text = "في عالم اليوم المتسارع نحتاج إلى إطلاق العنان لأفكارنا لتحقيق نقلة نوعية وثورة حقيقية."
    found_ar = detect_ai_slop(ar_text)
    for phrase in ("في عالم اليوم المتسارع", "إطلاق العنان", "نقلة نوعية", "ثورة حقيقية"):
        assert phrase in found_ar

    safe_ar_html, matched_ar = render_ai_slop_highlighted_html(ar_text)
    assert len(matched_ar) >= 4
    assert '<mark class="slop-mark"' in safe_ar_html

    en_text = (
        "Let's delve into this <script>alert(1)</script> game-changer "
        "to unlock and leverage the modern landscape."
    )
    safe_en_html, matched_en = render_ai_slop_highlighted_html(en_text)
    lower_matched = {m.lower() for m in matched_en}
    assert {"delve", "game-changer", "unlock", "leverage", "landscape"}.issubset(
        lower_matched
    )
    assert "<script>" not in safe_en_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in safe_en_html


# =============================================================================
# 3. Workspace Isolation (Voice Profile Paths + Slugify)
# =============================================================================


def test_workspace_voice_profile_isolation_and_slugify() -> None:
    default_path = Path(get_profile_path("x_single", DEFAULT_WORKSPACE_ID))
    brand_path = Path(get_profile_path("x_single", "roast_lab"))
    assert default_path.name == "x_single_voice.json"
    assert brand_path.name == "roast_lab__x_single_voice.json"
    assert default_path != brand_path

    assert slugify_workspace_id("Roast Lab Cairo") == "roast_lab_cairo"
    ar_slug = slugify_workspace_id("متجر القهوة المختصة")
    assert ar_slug.startswith("ws_") and len(ar_slug) > 4


# =============================================================================
# 4. Streamlit AppTest: Workspaces, Fact Vault UI, and AI-Slop Highlights in Preview
# =============================================================================


def _mock_catalog(free_only: bool = False) -> Dict[str, str]:
    return {"🆓 Stub Free Model [stub/free:free]": "openrouter/stub/free:free"}


def test_apptest_workspaces_fact_vault_and_ai_slop_preview(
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

    # Pre-seed a second workspace with isolated Fact Vault + dialect
    utils.ensure_database_migrated()
    utils.upsert_workspace(
        Workspace(
            id="roast_cairo",
            name="Roast Lab Cairo",
            active_platforms=["instagram_post", "facebook_post"],
            default_persona="business_sales",
            default_dialect="egyptian_colloquial",
        )
    )
    utils.upsert_fact(
        FactVaultEntry(
            workspace_id="roast_cairo",
            category="Pricing & Offers",
            content="Cold brew 95 EGP every Friday.",
            banned_phrases=["إطلاق العنان", "game-changer"],
        )
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Switch workspace from Default Studio -> Roast Lab Cairo
    ws_select = next(
        sb for sb in at.sidebar.selectbox if sb.key == "workspace_switcher_select"
    )
    ws_select.select("roast_cairo").run()
    assert not at.exception
    assert at.session_state["active_workspace_id"] == "roast_cairo"
    assert at.session_state["arabic_dialect"] == "egyptian_colloquial"
    assert at.session_state["platform_id"] == "instagram_post"
    assert len(at.session_state["fact_vault_entries"]) == 1

    # Add a new Fact Vault entry via UI in Roast Lab Cairo
    fv_content = next(ta for ta in at.text_area if ta.key == "fv_content_roast_cairo")
    fv_banned = next(ti for ti in at.text_input if ti.key == "fv_banned_roast_cairo")
    fv_content.set_value("Order via DM for 48h Cairo delivery.").run()
    fv_banned.set_value("نقلة نوعية, delve").run()
    fv_save = next(b for b in at.button if b.key == "fv_save_btn_roast_cairo")
    fv_save.click().run()
    assert not at.exception

    # Verify persisted to SQLite exclusively for roast_cairo (default stays empty)
    assert len(utils.list_facts("roast_cairo")) == 2
    assert len(utils.list_facts(DEFAULT_WORKSPACE_ID)) == 0

    # Seed a post containing Arabic & English AI-slop clichés -> Preview must highlight them
    at.session_state["optimizing_text"] = "cold brew launch"
    at.session_state["best_content"] = (
        "في عالم اليوم المتسارع نقدم لك تجربة game-changer للقهوة المختصة."
    )
    at.run()
    assert not at.exception

    all_md = "\n".join(m.value for m in at.markdown)
    assert '<mark class="slop-mark"' in all_md
    assert "في عالم اليوم المتسارع" in all_md
    assert "game-changer" in all_md
