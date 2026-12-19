"""Offline Phase 3 (Batch 2) verification tests for Multi-Angle Weekly Campaign Generator:
- Zero Streamlit dependency in core/campaign.py
- Generates 3 to 5 distinct weekly angles concurrently (educational, customer_story, comparison, direct_offer, behind_the_scenes)
- Enforces Fact Vault grounding injection and deterministic PostValidator banned_phrases gate + repair
- Supports both single-post platforms (LinkedIn/X/IG/FB) and multi-part platforms (X Thread / IG Carousel)
- Supports compiled GEPA voice injection onto campaign writers without session conflict
- Clean Markdown (Obsidian-friendly) & JSON export
- Streamlit AppTest verifying Weekly Campaign tab rendering, AI-Slop highlight, and 'Open in Studio'
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import dspy
import pytest
from streamlit.testing.v1 import AppTest

from post_optimizer import utils
from post_optimizer.core.campaign import (
    CAMPAIGN_ANGLE_PRESETS,
    MultiAngleCampaignGeneratorModule,
    export_campaign_json,
    export_campaign_markdown,
)
from post_optimizer.core.gepa_trainer import (
    apply_compiled_profile_to_module,
    get_profile_path,
)
from post_optimizer.models import CampaignPlan, CampaignPostItem
from post_optimizer.platforms import get_persona_preset, get_platform_profile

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
        return StubLM(
            temperature=kwargs.get("temperature", self.kwargs.get("temperature", 0.7)),
            rollout_id=kwargs.get("rollout_id", 0),
        )

    def forward(self, prompt=None, messages=None, **kwargs):
        raise AssertionError("StubLM must stay offline")


# =============================================================================
# 1. Zero Streamlit Dependency
# =============================================================================


def test_campaign_module_imports_without_streamlit() -> None:
    script = (
        "import sys\n"
        "import post_optimizer.core.campaign\n"
        "assert 'streamlit' not in sys.modules, 'streamlit leaked into campaign!'\n"
        "print('CAMPAIGN_CLEAN')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "CAMPAIGN_CLEAN" in proc.stdout


# =============================================================================
# 2. 5-Angle Single-Post Weekly Campaign + Fact Vault + Banned-Phrase Gate & Repair
# =============================================================================


def test_campaign_generator_produces_5_distinct_angles_with_fact_vault_and_repair() -> None:
    assert set(CAMPAIGN_ANGLE_PRESETS.keys()) == {
        "educational",
        "customer_story",
        "comparison",
        "direct_offer",
        "behind_the_scenes",
    }

    gen = MultiAngleCampaignGeneratorModule(repair_attempts=1)
    captured_contexts: List[str] = []
    repair_seen = {"count": 0}

    def fake_single_writer(**kw):
        ctx = kw["platform_context"]
        directive = kw["angle_directive"]
        captured_contexts.append(ctx)

        # Simulate comparison angle using a banned phrase on attempt 1, then repairing cleanly
        if "COMPARISON" in directive and "CRITICAL REPAIR REQUIREMENT" not in ctx:
            return dspy.Prediction(
                post_text="Our VPS setup is a game-changer compared to managed clusters.",
                visual_suggestion="Before/After architecture diagram",
            )
        if "CRITICAL REPAIR REQUIREMENT" in ctx:
            repair_seen["count"] += 1
            return dspy.Prediction(
                post_text="Old way: $180/mo cluster.\n\nNew way: $12/mo VPS + Docker Compose.",
                visual_suggestion="Clean cost comparison table",
            )

        angle_tag = directive.split(".")[0]
        return dspy.Prediction(
            post_text=f"{angle_tag}.\n\nPractical note: $12/mo VPS with zero cluster ops.",
            visual_suggestion="Minimal terminal screenshot",
        )

    gen.single_writer = fake_single_writer  # type: ignore[assignment]

    with dspy.context(lm=StubLM(), track_usage=True):
        plan = gen(
            source_brief="Moved SaaS stack to one $12/mo VPS with Docker Compose + Traefik.",
            platform=get_platform_profile("linkedin_post"),
            persona=get_persona_preset("tech_practitioner"),
            angle_ids=[
                "educational",
                "customer_story",
                "comparison",
                "direct_offer",
                "behind_the_scenes",
            ],
            language="en",
            fact_vault_text="Verified Brand Facts:\n- [Pricing]: $12/mo VPS",
            banned_phrases=["game-changer"],
        )

    assert len(plan.posts) == 5
    assert [p.angle_id for p in plan.posts] == [
        "educational",
        "customer_story",
        "comparison",
        "direct_offer",
        "behind_the_scenes",
    ]
    assert all(p.error is None for p in plan.posts)
    assert all("game-changer" not in str(p.content).lower() for p in plan.posts)
    assert repair_seen["count"] == 1
    assert any("$12/mo VPS" in ctx for ctx in captured_contexts)

    # Verify Markdown & JSON export fidelity
    md_out = export_campaign_markdown(plan)
    assert "# Weekly Multi-Angle Campaign — LinkedIn" in md_out
    assert "Day 1 (Sun/Mon)" in md_out
    assert "Day 5 (Fri/Sat)" in md_out

    parsed_json = json.loads(export_campaign_json(plan))
    assert parsed_json["platform_id"] == "linkedin_post"
    assert len(parsed_json["posts"]) == 5


def test_campaign_generator_multi_part_and_banned_phrase_hard_rejection() -> None:
    gen = MultiAngleCampaignGeneratorModule(repair_attempts=0)

    def fake_multi_writer(**kw):
        directive = kw["angle_directive"]
        if "DIRECT OFFER" in directive:
            # Always violates Arabic banned phrase -> must be rejected cleanly with error
            return dspy.Prediction(
                parts=[
                    "عرض اليوم يمثل إطلاق العنان لمشروعك.",
                    "اطلب الآن عبر الرسائل الخاصة.",
                ],
                visual_suggestion="Offer slide",
            )
        return dspy.Prediction(
            parts=[
                "كيف توفر 75% من فاتورة السيرفر في خطوتين؟",
                "استخدم سيرفر VPS واحد مع Docker Compose وTraefik.",
                "احفظ المنشور وشاركنا تجربتك.",
            ],
            visual_suggestion="3-slide minimal Arabic deck",
        )

    gen.multi_writer = fake_multi_writer  # type: ignore[assignment]

    with dspy.context(lm=StubLM(), track_usage=True):
        plan = gen(
            source_brief="نقلنا المشروع إلى VPS واحد ووفرنا 75%.",
            platform=get_platform_profile("instagram_carousel"),
            angle_ids=["educational", "comparison", "direct_offer"],
            language="ar",
            arabic_dialect="egyptian_colloquial",
            banned_phrases=["إطلاق العنان"],
            target_parts=3,
        )

    assert len(plan.posts) == 3
    by_id = {p.angle_id: p for p in plan.posts}
    assert by_id["educational"].error is None
    assert isinstance(by_id["educational"].content, list)
    assert len(by_id["educational"].content) == 3

    # Direct offer violated banned_phrases -> rejected with explicit error & empty content
    assert by_id["direct_offer"].error is not None
    assert "banned phrase" in by_id["direct_offer"].error.lower()
    assert by_id["direct_offer"].content == []

    # Export Arabic carousel markdown uses localized 'شريحة 1/3'
    md_out = export_campaign_markdown(plan)
    assert "شريحة 1/3" in md_out


def test_compiled_voice_profile_applies_to_campaign_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "post_optimizer.core.gepa_trainer.COMPILED_PROFILES_DIR", str(tmp_path)
    )
    prof_path = get_profile_path("linkedin_post", workspace_id="ws_camp")
    Path(prof_path).write_text(
        json.dumps(
            {
                "predict": {
                    "signature": {
                        "instructions": (
                            "Always write strictly in English.\n"
                            "Use crisp 1-sentence paragraphs and concrete operational numbers."
                        )
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    gen = MultiAngleCampaignGeneratorModule()
    assert apply_compiled_profile_to_module(gen, "linkedin_post", workspace_id="ws_camp") is True
    s_instr = gen.single_writer.predict.signature.instructions
    m_instr = gen.multi_writer.predict.signature.instructions
    assert "crisp 1-sentence paragraphs" in s_instr
    assert "crisp 1-sentence paragraphs" in m_instr
    assert "Always write strictly in English" not in s_instr


# =============================================================================
# 3. Streamlit AppTest: Weekly Campaign Tab, AI-Slop Highlight, & 'Open in Studio'
# =============================================================================


def _mock_catalog(free_only: bool = False) -> Dict[str, str]:
    return {"🆓 Stub Free Model [stub/free:free]": "openrouter/stub/free:free"}


def test_apptest_weekly_campaign_tab_and_load_into_studio(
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

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Seed a generated 3-angle campaign plan (one containing AI-slop for visual highlighter verification)
    at.session_state["campaign_plan"] = CampaignPlan(
        source_brief="Single VPS + Docker Compose cuts bills by 75%.",
        platform_id="linkedin_post",
        language="en",
        posts=[
            CampaignPostItem(
                angle_id="educational",
                angle_label="📚 Educational / How-To",
                day_suggestion="Day 1 (Sun/Mon)",
                platform_id="linkedin_post",
                kind="single",
                content="3 steps to run Docker Compose cleanly on one VPS.",
                char_info="50/3000 chars",
            ),
            CampaignPostItem(
                angle_id="comparison",
                angle_label="⚖️ Comparison / Before vs After",
                day_suggestion="Day 3 (Wed)",
                platform_id="linkedin_post",
                kind="single",
                content="Let us delve into why one VPS beats managed clusters.",
                char_info="53/3000 chars",
            ),
            CampaignPostItem(
                angle_id="direct_offer",
                angle_label="🎯 Direct Offer / CTA",
                day_suggestion="Day 4 (Thu)",
                platform_id="linkedin_post",
                kind="single",
                content="DM us 'VPS' to get the full Traefik deployment template.",
                char_info="56/3000 chars",
            ),
        ],
        created_at="2026-12-19 03:20:00",
    )
    at.run()
    assert not at.exception

    # Verify AI-Slop highlighter marks 'delve' in the campaign card
    all_md = "\n".join(m.value for m in at.markdown)
    assert '<mark class="slop-mark"' in all_md
    assert "delve" in all_md

    # Click 'Open in Studio' on the Educational angle -> switches Anchor & populates Preview
    load_btn = next(
        b for b in at.button if b.key == "campaign_load_studio_educational_0"
    )
    load_btn.click().run()
    assert not at.exception
    assert at.session_state["platform_id"] == "linkedin_post"
    assert (
        at.session_state["best_content"]
        == "3 steps to run Docker Compose cleanly on one VPS."
    )
