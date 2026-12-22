"""
Offline Phase 5 (Band 2 + Band 4) verification tests:
- Expanded Pluggable Register Packs: white_arabic_tech, gulf_tech_business, levantine_creator
  (plus stylistic refinements, Seed Corpus, Preferred Glossary, and platform shifts)
- Generalized Hybrid Drift Gate formal_drift_markers across all colloquial dialects
  (Egyptian, Gulf, Levantine, custom *_colloquial) while keeping 4-gram Egyptian-only
- Warmth / Register Dial (4 levels: formal_calm -> white_arabic -> educated_egyptian -> warm_brand)
  across platforms.py, storage/SQLite settings, service, CLI (--warmth + --debug-prompt),
  MCP tools, and Streamlit AppTest
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import dspy
import pytest
from streamlit.testing.v1 import AppTest

from post_optimizer import cli, service, utils
from post_optimizer.constants import WARMTH_LEVEL_ORDER
from post_optimizer.core.angles import PairwiseTournamentOptimizer
from post_optimizer.core.campaign import MultiAngleCampaignGeneratorModule
from post_optimizer.core.cascade import CascadeRepurposerModule
from post_optimizer.core.drift_gate import evaluate_drift, is_colloquial_dialect
from post_optimizer.core.glossary import match_glossary_entries
from post_optimizer.core.register_packs import (
    get_platform_register_shift,
    get_register_pack,
    list_register_packs,
)
from post_optimizer.core.validators import PostValidator
from post_optimizer.mcp_server import MCP_TOOLS, PostOptimizerMCPServer
from post_optimizer.models import (
    CampaignPlan,
    CampaignPostItem,
    CascadeDraft,
    PairwiseRunResult,
    TokenUsage,
)
from post_optimizer.platforms import (
    ARABIC_DIALECT_PRESETS,
    WARMTH_LEVEL_PRESETS,
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
    get_warmth_preset,
)

APP_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py"
)


def _isolate_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "phase5_test.db"
    monkeypatch.setattr(utils, "DB_FILE", str(db_path))
    return db_path


class _OfflineStubLM(dspy.LM):
    def __init__(self, temperature: float = 0.7) -> None:
        super().__init__(model="openai/stub", api_key="test", temperature=temperature)
        self.kwargs["temperature"] = temperature

    def copy(self, **kwargs: Any) -> "_OfflineStubLM":
        merged = dict(self.kwargs)
        merged.update(kwargs)
        return _OfflineStubLM(temperature=float(merged.get("temperature", 0.7)))


class _WarmthRecordingCampaignStub(MultiAngleCampaignGeneratorModule):
    captured_warmth: List[Any] = []
    captured_contexts: List[str] = []

    def __init__(self) -> None:
        super().__init__(repair_attempts=0)

    def forward(self, *args: Any, **kwargs: Any) -> CampaignPlan:  # type: ignore[override]
        prof = kwargs["platform"]
        ctx = build_platform_context_note(
            prof,
            kwargs["persona"],
            language=kwargs.get("language", "auto"),
            arabic_dialect=kwargs.get("arabic_dialect", "professional_modern"),
            fact_vault_text=kwargs.get("fact_vault_text", ""),
            register_pack=kwargs.get("register_pack"),
            input_text=kwargs.get("source_brief", ""),
            workspace_glossary=kwargs.get("workspace_glossary"),
            warmth_level=kwargs.get("warmth_level"),
        )
        self.__class__.captured_warmth.append(kwargs.get("warmth_level"))
        self.__class__.captured_contexts.append(ctx)
        return CampaignPlan(
            source_brief=kwargs["source_brief"],
            platform_id=prof.id,
            language=kwargs.get("language", "auto"),
            arabic_dialect=kwargs.get("arabic_dialect", "professional_modern"),
            posts=[
                CampaignPostItem(
                    angle_id="educational",
                    angle_label="Educational",
                    platform_id=prof.id,
                    content="نقلنا الخادم على VPS واحد مع Docker Compose وانخفضت الفاتورة 75%.",
                    hook_preview="نقلنا الخادم على VPS واحد",
                    char_info="64/3000",
                )
            ],
        )


class _WarmthRecordingCascadeStub(CascadeRepurposerModule):
    captured_warmth: List[Any] = []
    captured_rules: Dict[str, str] = {}

    def __init__(self) -> None:
        super().__init__(repair_attempts=0)

    def forward(self, *args: Any, **kwargs: Any) -> List[CascadeDraft]:  # type: ignore[override]
        self.__class__.captured_warmth.append(kwargs.get("warmth_level"))
        drafts: List[CascadeDraft] = []
        query_text = f"{kwargs.get('original_concept', '')}\n{kwargs.get('anchor_content', '')}"
        for pid in kwargs["target_platform_ids"]:
            prof = get_platform_profile(pid)
            self.__class__.captured_rules[pid] = build_platform_context_note(
                prof,
                kwargs["persona"],
                language=kwargs.get("language", "auto"),
                arabic_dialect=kwargs.get("arabic_dialect", "professional_modern"),
                fact_vault_text=kwargs.get("fact_vault_text", ""),
                register_pack=kwargs.get("register_pack"),
                input_text=query_text,
                workspace_glossary=kwargs.get("workspace_glossary"),
                warmth_level=kwargs.get("warmth_level"),
            )
            drafts.append(
                CascadeDraft(
                    platform_id=pid,
                    platform_label=prof.name,
                    kind=prof.kind,
                    content="VPS واحد + Docker Compose وفّروا 75%.",
                    char_info="36",
                )
            )
        return drafts


# =============================================================================
# 1. Expanded Bundled Register Packs (5 Flagship Packs + Stylistic Refinements)
# =============================================================================


def test_five_bundled_register_packs_order_content_and_stylistic_refinements(
    tmp_path: Path,
) -> None:
    packs = list_register_packs(custom_dir=str(tmp_path))
    ids = [p.id for p in packs]
    assert ids[:5] == [
        "egyptian_tech_builder",
        "egyptian_business_brand",
        "white_arabic_tech",
        "gulf_tech_business",
        "levantine_creator",
    ]
    assert "levantine_colloquial" in ARABIC_DIALECT_PRESETS

    white = get_register_pack("white_arabic_tech", custom_dir=str(tmp_path))
    gulf = get_register_pack("gulf_tech_business", custom_dir=str(tmp_path))
    levant = get_register_pack("levantine_creator", custom_dir=str(tmp_path))
    assert white is not None and gulf is not None and levant is not None

    for pack in (white, gulf, levant):
        assert len(pack.seed_corpus) == 5
        assert len(pack.glossary) >= 10
        assert get_platform_register_shift(pack, "linkedin_post")
        assert get_platform_register_shift(pack, "x_single")
        assert get_platform_register_shift(pack, "instagram_post")
        assert pack.drift_rules.enable_ngram_signal is False

    # Stylistic refinement #1: white_arabic_tech prefers active voice over stiff passives
    white_outputs = "\n".join(s.output_text for s in white.seed_corpus)
    assert "نحلّها بسطر SQL واحد" in white_outputs
    assert "ونكتشف الأخطاء قبل الـ merge" in white_outputs
    assert "تُحلّ" not in white_outputs
    assert "وتُكتشف الأخطاء" not in white_outputs

    # Stylistic refinement #2: levantine_creator unified on بنأكد / وبنرشحلك
    levant_outputs = "\n".join(s.output_text for s in levant.seed_corpus)
    assert "بنأكد طلبك خلال ساعة" in levant_outputs
    assert "وبنرشحلك الأنسب" in levant_outputs
    assert "منأكد" not in levant_outputs
    assert "ومنرشحلك" not in levant_outputs

    # Stylistic refinement #3: gulf_tech_business has شيّك + PR and LLM in glossary
    gulf_outputs = "\n".join(s.output_text for s in gulf.seed_corpus)
    assert "شيّك على الـ slow query log" in gulf_outputs
    gulf_targets = {g.target for g in gulf.glossary}
    assert {"PR", "LLM", "Docker Compose", "SaaS", "DM", "واتساب"}.issubset(gulf_targets)

    # Glossary matching works on Gulf & Levantine inputs
    gulf_hits = match_glossary_entries(
        "مراجعة طلب سحب كبير مع النموذج اللغوي الكبير وDocker Compose", gulf.glossary
    )
    assert {"PR", "LLM", "Docker Compose"}.issubset({e.target for e in gulf_hits})


# =============================================================================
# 2. Generalized Drift Gate Across Colloquial Dialects (Gulf & Levantine)
# =============================================================================


def test_drift_gate_generalized_to_gulf_levantine_and_white_arabic() -> None:
    assert is_colloquial_dialect("egyptian_colloquial") is True
    assert is_colloquial_dialect("gulf_colloquial") is True
    assert is_colloquial_dialect("levantine_colloquial") is True
    assert is_colloquial_dialect("moroccan_colloquial") is True
    assert is_colloquial_dialect("professional_modern") is False
    assert is_colloquial_dialect("formal_msa") is False

    gulf = get_register_pack("gulf_tech_business")
    levant = get_register_pack("levantine_creator")
    white = get_register_pack("white_arabic_tech")
    assert gulf is not None and levant is not None and white is not None

    # Clean Gulf post passes without 4-gram interference
    clean_gulf = (
        "أغلب المشاريع التقنية الصغيرة تضيع وقتها في تعقيد الـ infrastructure قبل ما يوصلها أول 100 مستخدم. "
        "نقلنا السيرفر على VPS واحد مع Docker Compose وSQLite WAL، والفاتورة نزلت 75% والـ deployment الحين يخلص بأقل من دقيقة."
    )
    rep_gulf_ok = evaluate_drift(clean_gulf, register_pack=gulf)
    assert rep_gulf_ok.is_clean is True
    assert rep_gulf_ok.ngram_applied is False

    # Formal MSA drift inside Gulf pack triggers Gulf-specific error & repair hint (without 4-gram)
    drifted_gulf = (
        "سوف نقوم بتنفيذ هذا التحديث من أجل تحسين الأداء بشكل ملحوظ "
        "للنظام الذي نعتمد عليه والذي يعمل في الخادم الرئيسي."
    )
    rep_gulf_bad = evaluate_drift(drifted_gulf, register_pack=gulf)
    assert rep_gulf_bad.is_clean is False
    assert rep_gulf_bad.ngram_applied is False
    assert rep_gulf_bad.formal_drift_count >= 4
    assert any("natural Gulf Arabic" in err for err in rep_gulf_bad.errors)
    assert "natural Gulf Arabic" in rep_gulf_bad.repair_hint

    # Clean Levantine post passes cleanly
    clean_levant = (
        "أكتر شي بيضايق أي حدا بيطلب أونلاين مش السعر — هو إنه يبعت رسالة ويضل ناطر يومين. "
        "عشان هيك بشغلنا بنأكد طلبك خلال ساعة وبتوصلك رسالة على واتساب بموعد التوصيل بالضبط."
    )
    val_lev_ok = PostValidator.validate_single(
        clean_levant,
        platform=get_platform_profile("facebook_post"),
        register_pack=levant,
    )
    assert val_lev_ok.is_valid is True

    # Formal MSA drift inside Levantine pack triggers Levantine-specific error & repair hint
    drifted_levant = (
        "علاوة على ذلك، سوف نقوم بتوفير الباقة الجديدة من أجل خدمة العميل الذي يبحث عن الجودة والذي يهتم بالتفاصيل."
    )
    rep_lev_bad = evaluate_drift(drifted_levant, register_pack=levant)
    assert rep_lev_bad.is_clean is False
    assert rep_lev_bad.ngram_applied is False
    assert any("natural Levantine Arabic" in err for err in rep_lev_bad.errors)
    assert "natural Levantine Arabic" in rep_lev_bad.repair_hint

    # White Arabic Tech: allows clean modern Arabic connectors without false positives, but blocks anti-bot templates
    clean_white = (
        "نقلنا الخادم من cluster مُدار إلى VPS واحد مع Docker Compose وSQLite WAL "
        "من أجل تقليل التعقيد؛ انخفضت الفاتورة 75% وأصبح الـ deployment ينتهي في أقل من دقيقة."
    )
    rep_white_ok = evaluate_drift(clean_white, register_pack=white)
    assert rep_white_ok.is_clean is True
    assert rep_white_ok.ngram_applied is False

    bot_white = "في عالم اليوم المتسارع، هذا النظام ليس مجرد أداة بل هو ثورة حقيقية في عالم البرمجة."
    rep_white_bad = evaluate_drift(bot_white, register_pack=white)
    assert rep_white_bad.is_clean is False
    assert len(rep_white_bad.anti_bot_matches) >= 2


# =============================================================================
# 3. Warmth / Register Dial (4 Levels in platforms.py & Context Injection)
# =============================================================================


def test_warmth_register_dial_presets_and_prompt_injection() -> None:
    assert tuple(WARMTH_LEVEL_PRESETS.keys()) == WARMTH_LEVEL_ORDER == (
        "formal_calm",
        "white_arabic",
        "educated_egyptian",
        "warm_brand",
    )
    assert get_warmth_preset("") is None
    assert get_warmth_preset("auto") is None
    assert get_warmth_preset("white_arabic") is not None

    linkedin = get_platform_profile("linkedin_post")
    persona = get_persona_preset("tech_practitioner")
    tech_pack = get_register_pack("egyptian_tech_builder")
    assert tech_pack is not None

    # Tuning dial to white_arabic over egyptian_tech_builder emits explicit override note
    ctx_override = build_platform_context_note(
        linkedin,
        persona,
        language="ar",
        register_pack=tech_pack,
        warmth_level="white_arabic",
    )
    assert "Warmth / Register Dial (" in ctx_override
    assert "عربي أبيض مثقّف" in ctx_override
    assert "User tuned dial from pack default 'educated_egyptian' to 'white_arabic'" in ctx_override
    assert "warmth=white_arabic" in ctx_override

    # Without Register Pack, Warmth Dial still guides reader distance cleanly
    ctx_standalone = build_platform_context_note(
        linkedin,
        persona,
        language="ar",
        warmth_level="formal_calm",
    )
    assert "Warmth / Register Dial (" in ctx_standalone
    assert "فصحى حديثة رايقة" in ctx_standalone

    # English output skips Arabic Warmth Dial injection
    ctx_en = build_platform_context_note(
        linkedin,
        persona,
        language="en",
        warmth_level="warm_brand",
    )
    assert "Warmth / Register Dial" not in ctx_en


# =============================================================================
# 4. Persistence, CLI (`--warmth`), Service & MCP Integration
# =============================================================================


def test_cli_mcp_and_settings_warmth_dial_and_expanded_packs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _isolate_db(tmp_path, monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")

    # 1. SQLite settings persist valid warmth_level and sanitize invalid values
    settings = utils.load_settings()
    settings["warmth_level"] = "white_arabic"
    utils.save_settings(settings)
    assert utils.load_settings()["warmth_level"] == "white_arabic"

    bad_settings = utils.load_settings()
    bad_settings["warmth_level"] = "invalid_level"
    utils.save_settings(bad_settings)
    assert utils.load_settings()["warmth_level"] == ""

    # 2. CLI `packs list --json` returns all 5 bundled packs
    assert cli.main(["packs", "list", "--json"]) == 0
    packs_json = json.loads(capsys.readouterr().out)
    assert packs_json["count"] >= 5
    assert {p["id"] for p in packs_json["register_packs"]} >= {
        "egyptian_tech_builder",
        "egyptian_business_brand",
        "white_arabic_tech",
        "gulf_tech_business",
        "levantine_creator",
    }

    # 3. CLI generate/campaign/cascade with `--warmth` & `--debug-prompt`
    monkeypatch.setattr(service, "create_isolated_lm", lambda *a, **kw: _OfflineStubLM())
    monkeypatch.setattr(
        service, "create_evaluator_lm", lambda *a, **kw: _OfflineStubLM(temperature=0.0)
    )
    monkeypatch.setattr(
        PairwiseTournamentOptimizer,
        "run",
        lambda self, idea: PairwiseRunResult(
            best_content="VPS واحد + Docker Compose وفّروا 75% من التكلفة.",
            winner_index=0,
            candidates=[
                {
                    "angle": "Direct",
                    "draft": "VPS واحد + Docker Compose وفّروا 75% من التكلفة.",
                    "chars": "46/3000",
                    "valid": "yes",
                }
            ],
            matchups=[],
            evaluation=None,
            usage=TokenUsage(prompt_tokens=90, completion_tokens=30, total_tokens=120, calls=1),
        ),
    )

    assert (
        cli.main(
            [
                "generate",
                "--platform",
                "linkedin_post",
                "--pack",
                "gulf_tech_business",
                "--warmth",
                "white_arabic",
                "--text",
                "نقلنا السيرفر إلى VPS واحد مع Docker Compose.",
                "--debug-prompt",
                "--no-save",
                "--json",
            ]
        )
        == 0
    )
    gen_cap = capsys.readouterr()
    gen_out = json.loads(gen_cap.out)
    assert gen_out["register_pack_id"] == "gulf_tech_business"
    assert gen_out["warmth_level"] == "white_arabic"
    assert "[DEBUG] Warmth / Register Dial: white_arabic" in gen_cap.err
    assert "Warmth / Register Dial (" in gen_cap.err

    # Campaign `--warmth`
    _WarmthRecordingCampaignStub.captured_warmth = []
    _WarmthRecordingCampaignStub.captured_contexts = []
    monkeypatch.setattr(
        service, "MultiAngleCampaignGeneratorModule", _WarmthRecordingCampaignStub
    )
    assert (
        cli.main(
            [
                "campaign",
                "--platform",
                "linkedin_post",
                "--pack",
                "white_arabic_tech",
                "--warmth",
                "formal_calm",
                "--angles",
                "educational",
                "--text",
                "نقلنا السيرفر إلى VPS واحد مع Docker Compose.",
                "--format",
                "json",
            ]
        )
        == 0
    )
    camp_out = json.loads(capsys.readouterr().out)
    assert camp_out["warmth_level"] == "formal_calm"
    assert _WarmthRecordingCampaignStub.captured_warmth == ["formal_calm"]
    assert "فصحى حديثة رايقة" in _WarmthRecordingCampaignStub.captured_contexts[0]

    # Cascade `--warmth`
    _WarmthRecordingCascadeStub.captured_warmth = []
    _WarmthRecordingCascadeStub.captured_rules = {}
    monkeypatch.setattr(service, "CascadeRepurposerModule", _WarmthRecordingCascadeStub)
    assert (
        cli.main(
            [
                "cascade",
                "--source-platform",
                "linkedin_post",
                "--targets",
                "x_single",
                "--pack",
                "levantine_creator",
                "--warmth",
                "warm_brand",
                "--text",
                "VPS واحد + Docker Compose.",
                "--json",
            ]
        )
        == 0
    )
    casc_out = json.loads(capsys.readouterr().out)
    assert casc_out["warmth_level"] == "warm_brand"
    assert _WarmthRecordingCascadeStub.captured_warmth == ["warm_brand"]
    assert "عامية قريبة ودافئة" in _WarmthRecordingCascadeStub.captured_rules["x_single"]

    # 4. MCP schemas include `warmth_level` and `validate_post` enforces Gulf/Levantine drift
    tool_map = {t["name"]: t for t in MCP_TOOLS}
    for tname in ("generate_post", "generate_campaign", "cascade_repurpose"):
        assert "warmth_level" in tool_map[tname]["inputSchema"]["properties"]

    server = PostOptimizerMCPServer()
    r_packs = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "list_register_packs", "arguments": {}},
        }
    )
    assert r_packs is not None and r_packs["result"]["structuredContent"]["count"] >= 5

    r_val = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "validate_post",
                "arguments": {
                    "platform_id": "linkedin_post",
                    "register_pack_id": "gulf_tech_business",
                    "content": "سوف نقوم بتنفيذ هذا المشروع من أجل تحسين الأداء بشكل ملحوظ.",
                },
            },
        }
    )
    assert r_val is not None
    sc = r_val["result"]["structuredContent"]
    assert sc["is_valid"] is False
    assert sc["drift_report"]["ngram_applied"] is False
    assert any("natural Gulf Arabic" in e for e in sc["errors"])


# =============================================================================
# 5. Streamlit AppTest: Warmth / Register Dial + Gulf/Levantine Drift Highlight
# =============================================================================


def test_apptest_warmth_register_dial_and_gulf_drift_preview_highlight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_db(tmp_path, monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")

    from post_optimizer.ui import cache as ui_cache

    monkeypatch.setattr(
        ui_cache,
        "cached_openrouter_catalog",
        lambda free_only=False: (
            {"Test Free Model": "openrouter/test/model:free"},
            {},
        ),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Warmth / Register Dial slider is visible in Creator Mode
    dial_sliders = [
        sl for sl in at.sidebar.select_slider if sl.key == "warmth_register_dial_slider"
    ]
    assert len(dial_sliders) == 1
    dial_sliders[0].set_value("white_arabic").run()
    assert not at.exception
    assert at.session_state["warmth_level"] == "white_arabic"
    assert utils.load_settings()["warmth_level"] == "white_arabic"

    # Select Gulf pack via sidebar selectbox and render drifted Arabic text
    pack_selects = [sb for sb in at.sidebar.selectbox if sb.key == "register_pack_select"]
    assert len(pack_selects) == 1
    pack_selects[0].select("gulf_tech_business").run()
    assert not at.exception
    assert at.session_state["register_pack_id"] == "gulf_tech_business"

    at.session_state["platform_id"] = "linkedin_post"
    at.session_state["best_content"] = (
        "سوف نقوم بتنفيذ التحديث من أجل تحسين الأداء بشكل ملحوظ."
    )
    at.run()
    assert not at.exception

    all_md = "\n".join(m.value for m in at.markdown)
    assert '<mark class="drift-mark"' in all_md
    assert "Register Drift Gate:" in all_md
    assert "natural Gulf Arabic" in all_md
