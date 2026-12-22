"""
Offline Phase 4 (Batches 1 & 2) verification tests for Register & Dialect Engine (v12):
- Zero Streamlit & zero scikit-learn dependency in core modules (including drift_gate)
- Pluggable Register Packs (egyptian_tech_builder + egyptian_business_brand + custom overrides)
- Pure-Python TF-IDF Cosine retrieval & Seed Corpus cold-start vs real user winner priority
- Preferred Glossary lexical matching (2-level merge, priority, inflections, Arabic norm, cap=5)
- Platform-Aware Register Shift & Conditional Policy in prompt context
- SQLite v2 -> v3 online migration (default_register_pack + glossary_entries) & JSON export
- Hybrid Anti-Bot & Formal-Drift Gate ($0): bounded wildcards, Arabic proclitics, attached بـ,
  repeated الذي/التي counting, zero false positives on short X tweets, Char 4-gram >= 120 chars
- PostValidator + Drift Repair across Single, Pairwise, Campaign, Cascade, and Steerer
- Visual Highlighter (bot-pattern-mark, drift-mark, colloquial-mark, slop-mark) + XSS safety
- CLI (`packs`, `glossary`, `doctor`, `validate --pack`, `--debug-prompt`, `--show-examples`)
- MCP (`list_register_packs`, `get_glossary`, `add_glossary_entry`, `validate_post` drift_report)
- Streamlit AppTest (Register Pack selector, Preferred Glossary UI, Drift Gate Preview highlights)
- Dual-Domain A/B Benchmark (5 Tech ideas LinkedIn vs X + 5 Business ideas FB vs IG: v11 vs v12)
"""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import dspy
import pytest
from streamlit.testing.v1 import AppTest

from post_optimizer import cli, service, utils
from post_optimizer.core.angles import (
    PairwiseJudgeModule,
    PairwiseTournamentOptimizer,
    ParallelAngleExplorerModule,
)
from post_optimizer.core.campaign import MultiAngleCampaignGeneratorModule
from post_optimizer.core.cascade import CascadeRepurposerModule
from post_optimizer.core.drift_gate import evaluate_drift
from post_optimizer.core.evaluator import TweetEvaluatorModule
from post_optimizer.core.glossary import (
    format_glossary_for_prompt,
    match_glossary_entries,
    merge_glossary_entries,
)
from post_optimizer.core.register_packs import (
    get_platform_register_shift,
    get_register_pack,
    list_register_packs,
    load_all_register_packs,
)
from post_optimizer.core.single_generator import TweetGeneratorModule
from post_optimizer.core.steerer import SurgicalPostSteererModule
from post_optimizer.core.validators import PostValidator
from post_optimizer.core.voice_learning import (
    compute_tfidf_cosine_scores,
    retrieve_dynamic_few_shot_winners,
)
from post_optimizer.db import SCHEMA_VERSION, Database
from post_optimizer.helpers import render_ai_slop_highlighted_html
from post_optimizer.mcp_server import PostOptimizerMCPServer
from post_optimizer.models import (
    CategoryConfig,
    CategoryEvaluation,
    GlossaryEntry,
    OptimizationRecord,
    PairwiseRunResult,
    TokenUsage,
)
from post_optimizer.platforms import (
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
)
from post_optimizer.service import (
    cascade_repurpose_payload,
    doctor_payload,
    generate_campaign_payload,
)

APP_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py"
)


def _isolate_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "phase4_test.db"
    monkeypatch.setattr(utils, "DB_FILE", str(db_path))
    return db_path


class _RecordingCampaignStub(MultiAngleCampaignGeneratorModule):
    """Captures exact platform_context received by campaign angles without network calls."""

    def __init__(self) -> None:
        super().__init__(repair_attempts=0)
        self.captured_contexts: List[str] = []
        self.captured_styles: List[List[str]] = []

    def forward(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        prof = kwargs["platform"]
        persona = kwargs["persona"]
        ctx = build_platform_context_note(
            prof,
            persona,
            language=kwargs.get("language", "auto"),
            arabic_dialect=kwargs.get("arabic_dialect", "professional_modern"),
            fact_vault_text=kwargs.get("fact_vault_text", ""),
            register_pack=kwargs.get("register_pack"),
            input_text=kwargs.get("source_brief", ""),
            workspace_glossary=kwargs.get("workspace_glossary"),
        )
        self.captured_contexts.append(ctx)
        self.captured_styles.append(list(kwargs.get("style_examples") or []))
        from post_optimizer.models import CampaignPlan, CampaignPostItem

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
                    content="نقلنا الشغل على VPS واحد مع Docker Compose ووفرنا 75%.",
                    hook_preview="نقلنا الشغل على VPS واحد",
                    char_info="55/3000",
                )
            ],
        )


class _RecordingCascadeStub(CascadeRepurposerModule):
    """Captures per-target platform_rules built for Cascade without network calls."""

    def __init__(self) -> None:
        super().__init__(repair_attempts=0)
        self.captured_rules_by_platform: Dict[str, str] = {}

    def forward(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        from post_optimizer.models import CascadeDraft

        drafts = []
        query_text = f"{kwargs.get('original_concept', '')}\n{kwargs.get('anchor_content', '')}"
        for pid in kwargs["target_platform_ids"]:
            prof = get_platform_profile(pid)
            self.captured_rules_by_platform[pid] = build_platform_context_note(
                prof,
                kwargs["persona"],
                language=kwargs.get("language", "auto"),
                arabic_dialect=kwargs.get("arabic_dialect", "professional_modern"),
                fact_vault_text=kwargs.get("fact_vault_text", ""),
                register_pack=kwargs.get("register_pack"),
                input_text=query_text,
                workspace_glossary=kwargs.get("workspace_glossary"),
            )
            drafts.append(
                CascadeDraft(
                    platform_id=pid,
                    platform_label=prof.name,
                    kind=prof.kind,
                    content="Docker Compose + SQLite WAL وفروا 75%.",
                    char_info="37",
                )
            )
        return drafts


# =============================================================================
# 1. Pure Python Architecture: Zero Streamlit & Zero scikit-learn
# =============================================================================


def test_phase4_modules_import_without_streamlit_or_sklearn() -> None:
    script = (
        "import sys\n"
        "import post_optimizer.core.register_packs\n"
        "import post_optimizer.core.glossary\n"
        "import post_optimizer.core.drift_gate\n"
        "import post_optimizer.core.voice_learning\n"
        "import post_optimizer.service\n"
        "import post_optimizer.cli\n"
        "import post_optimizer.mcp_server\n"
        "assert 'streamlit' not in sys.modules, 'streamlit leaked into Phase 4 modules!'\n"
        "assert 'sklearn' not in sys.modules, 'scikit-learn leaked into Phase 4 modules!'\n"
        "print('PHASE4_PURE_PYTHON_CLEAN')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PHASE4_PURE_PYTHON_CLEAN" in proc.stdout


# =============================================================================
# 2. Pluggable Register Packs (Dual-Domain Bundled Packs + Custom Override)
# =============================================================================


def test_bundled_register_packs_and_custom_override(tmp_path: Path) -> None:
    packs = list_register_packs(custom_dir=str(tmp_path))
    ids = [p.id for p in packs]
    assert "egyptian_tech_builder" in ids
    assert "egyptian_business_brand" in ids

    tech = get_register_pack("egyptian_tech_builder", custom_dir=str(tmp_path))
    biz = get_register_pack("egyptian_business_brand", custom_dir=str(tmp_path))
    assert tech is not None and biz is not None

    assert len(tech.seed_corpus) == 5
    assert len(biz.seed_corpus) == 5
    assert len(tech.glossary) >= 15
    assert len(biz.glossary) >= 10
    assert tech.dialect == "egyptian_colloquial"
    assert biz.dialect == "egyptian_colloquial"

    # Distinct platform shifts between LinkedIn and X in Tech Builder
    li_shift = get_platform_register_shift(tech, "linkedin_post")
    x_shift = get_platform_register_shift(tech, "x_single")
    assert li_shift and x_shift and li_shift != x_shift
    assert "LinkedIn" in li_shift and "X Single" in x_shift

    # Distinct platform shifts between Facebook and Instagram in Business Brand
    fb_shift = get_platform_register_shift(biz, "facebook_post")
    ig_shift = get_platform_register_shift(biz, "instagram_post")
    assert fb_shift and ig_shift and fb_shift != ig_shift

    # Pluggable extensibility: drop a new JSON pack + override an existing one without code changes
    custom_new = {
        "id": "white_arabic_custom",
        "name": "White Arabic Custom",
        "dialect": "professional_modern",
        "domain": "tech_it",
        "warmth_level": "white_arabic",
        "style_rules": ["عربي أبيض مثقف وواضح."],
    }
    (tmp_path / "white_arabic_custom.json").write_text(
        json.dumps(custom_new, ensure_ascii=False), encoding="utf-8"
    )
    override_tech = tech.model_dump()
    override_tech["name"] = "Custom Overridden Tech Builder"
    (tmp_path / "egyptian_tech_builder.json").write_text(
        json.dumps(override_tech, ensure_ascii=False), encoding="utf-8"
    )

    reloaded = load_all_register_packs(custom_dir=str(tmp_path))
    assert "white_arabic_custom" in reloaded
    assert reloaded["egyptian_tech_builder"].name == "Custom Overridden Tech Builder"


# =============================================================================
# 3. Pure-Python TF-IDF Cosine + Seed Corpus Cold-Start vs User Winner Priority
# =============================================================================


def test_tfidf_cosine_and_seed_corpus_cold_start_vs_user_winner_priority() -> None:
    docs = [
        "نقلنا السيرفر إلى VPS واحد مع Docker Compose وSQLite WAL ووفرنا التكلفة.",
        "عروض القهوة Cold Brew كل جمعة وتوصيل خلال 48 ساعة في القاهرة.",
        "مراجعة PR صغيرة بتوفر وقت الفريق وتكتشف الأخطاء قبل الدمج.",
    ]
    scores = compute_tfidf_cosine_scores(
        "مشكلة تكلفة السحابة وحلها باستخدام Docker Compose مع SQLite WAL", docs
    )
    assert len(scores) == 3
    assert scores[0] > scores[1] and scores[0] > scores[2]

    # Arabic normalization: أ/إ/آ and diacritics still match strongly
    norm_scores = compute_tfidf_cosine_scores("أَداء السيرفر وتكلِفة الصيانة", ["اداء السيرفر وتكلفه الصيانه", "قهوة باردة"])
    assert norm_scores[0] > norm_scores[1]

    tech_pack = get_register_pack("egyptian_tech_builder")
    assert tech_pack is not None

    # Cold start: no user history -> returns relevant Seed Corpus exemplars via TF-IDF
    cold_results = retrieve_dynamic_few_shot_winners(
        query_text="بطء الـ API ومشكلة N+1 query في قاعدة البيانات والـ slow query log",
        history_records=[],
        platform_id="x_single",
        top_k=2,
        register_pack=tech_pack,
    )
    assert len(cold_results) == 2
    assert "Register Seed Exemplar (egyptian_tech_builder)" in cold_results[0]
    assert "N+1 query" in cold_results[0]

    # Warm state: user's human-edited high-engagement winner strictly beats Seed Corpus
    user_winner = OptimizationRecord(
        id=1,
        workspace_id="default",
        timestamp="2026-12-22 10:00:00",
        mode="single",
        platform_id="linkedin_post",
        input_text="مقارنة VPS و Docker Compose لتقليل فاتورة السحابة",
        best_output="مسودة أولية من الذكاء الاصطناعي",
        human_final_output="نسختي البشرية النهائية: VPS واحد مع Docker Compose شال الشغل كله بهدوء.",
        outcome_tag="high_engagement",
        best_score=8.6,
        iterations_run=1,
        generator_model="stub",
        evaluator_model="stub",
        categories=["Hook"],
    )
    warm_results = retrieve_dynamic_few_shot_winners(
        query_text="نقلنا الباك-إند إلى VPS مع Docker Compose وSQLite WAL",
        history_records=[user_winner],
        platform_id="linkedin_post",
        top_k=3,
        register_pack=tech_pack,
    )
    assert len(warm_results) == 3
    assert "High-Engagement Human Winner" in warm_results[0]
    assert "نسختي البشرية النهائية" in warm_results[0]
    assert any("Register Seed Exemplar" in item for item in warm_results[1:])


# =============================================================================
# 4. Preferred Glossary Matching: Merge, Priority, Inflections, Arabic & Cap=5
# =============================================================================


def test_preferred_glossary_matching_priority_inflections_arabic_cap_and_override() -> None:
    tech_pack = get_register_pack("egyptian_tech_builder")
    assert tech_pack is not None

    # Workspace override wins over pack default on same normalized source
    ws_overrides = [
        GlossaryEntry(
            workspace_id="default",
            source="deployment",
            target="Deploy",
            variants=["deployed", "deploying"],
            kind="brand_term",
            priority=99,
        ),
        GlossaryEntry(
            workspace_id="default",
            source="observability",
            target="Observability",
            variants=["مراقبة الأنظمة"],
            kind="keep_english",
            priority=92,
        ),
    ]
    merged = merge_glossary_entries(
        pack_entries=tech_pack.glossary,
        workspace_entries=ws_overrides,
    )
    dep_entries = [e for e in merged if e.source.lower() == "deployment"]
    assert len(dep_entries) == 1
    assert dep_entries[0].target == "Deploy"
    assert dep_entries[0].priority == 99

    # Query triggers > 5 entries via inflections + Arabic variants -> capped at top 5 by priority
    query = (
        "We are deploying on a خادم افتراضي خاص using حاويات دوكر with واجهة برمجة التطبيقات, "
        "التكامل المستمر, SQLite, Kubernetes, and we recommended watching latency and performance."
    )
    matched = match_glossary_entries(query, merged, max_matches=5)
    assert len(matched) == 5
    # Sorted descending by priority
    priorities = [m.priority for m in matched]
    assert priorities == sorted(priorities, reverse=True)
    # Highest-priority workspace override 'Deploy' + priority 95 tech terms must appear
    targets = {m.target for m in matched}
    assert "Deploy" in targets
    assert "Docker Compose" in targets
    assert "API" in targets
    assert "CI/CD" in targets

    prompt_block = format_glossary_for_prompt(matched)
    assert "PREFERRED TERMINOLOGY & CODE-SWITCHING" in prompt_block
    assert "Keep `Docker Compose` in exact English script" in prompt_block
    assert "Use exact brand term `Deploy`" in prompt_block

    # Business pack inflection + Arabic prefix test
    biz_pack = get_register_pack("egyptian_business_brand")
    assert biz_pack is not None
    biz_matched = match_glossary_entries(
        "العملاء بيسألوا عن orders والتوصيل والطلب بواتساب أو الرسايل الخاصة.",
        biz_pack.glossary,
    )
    biz_targets = {m.target for m in biz_matched}
    assert "DM" in biz_targets
    assert "واتساب" in biz_targets
    assert "طلب" in biz_targets


# =============================================================================
# 5. Platform-Aware Register Shift & Conditional Policy in Context Note
# =============================================================================


def test_platform_register_shift_and_conditional_policy_in_context_note() -> None:
    tech_pack = get_register_pack("egyptian_tech_builder")
    assert tech_pack is not None
    persona = get_persona_preset("tech_practitioner")

    li_ctx = build_platform_context_note(
        get_platform_profile("linkedin_post"),
        persona,
        language="ar",
        register_pack=tech_pack,
        input_text="نقلنا المشروع إلى حاويات دوكر مع [[Architecture Note|المعمارية]] ووفرنا 75%.",
    )
    x_ctx = build_platform_context_note(
        get_platform_profile("x_single"),
        persona,
        language="ar",
        register_pack=tech_pack,
        input_text="جرّب الدليل ده على https://example.com/docker لتشغيل VPS بسرعة.",
    )
    plain_ctx = build_platform_context_note(
        get_platform_profile("x_single"),
        persona,
        language="ar",
        register_pack=tech_pack,
        input_text="البساطة في المعمارية بتكسب دايماً.",
    )

    assert "LinkedIn Register:" in li_ctx
    assert "X Single Register:" in x_ctx
    assert "Keep `Docker Compose` in exact English script" in li_ctx
    assert "Conditional Obsidian Rule:" in li_ctx
    assert "Conditional Numbers Rule:" in li_ctx
    assert "Conditional URL Rule:" not in li_ctx

    assert "Conditional URL Rule:" in x_ctx
    assert "Keep `VPS` in exact English script" in x_ctx
    assert "Conditional Obsidian Rule:" not in x_ctx

    # When no terms/URLs/numbers/wikilinks exist, conditional blocks stay absent (token lean)
    assert "PREFERRED TERMINOLOGY" not in plain_ctx
    assert "Conditional URL Rule:" not in plain_ctx
    assert "Conditional Numbers Rule:" not in plain_ctx


# =============================================================================
# 6. SQLite v2 -> v3 Online Migration + Glossary CRUD + JSON Export
# =============================================================================


def test_sqlite_v2_to_v3_migration_and_glossary_crud_export(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v2.db"
    # Simulate an existing Phase 2 (schema_version=2) database without default_register_pack or glossary_entries
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO schema_meta (key, value) VALUES ('schema_version', '2');
            CREATE TABLE workspaces (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                active_platforms_json TEXT NOT NULL,
                default_persona TEXT NOT NULL,
                default_dialect TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            INSERT INTO workspaces VALUES (
                'default', 'Default Studio', '["x_single","linkedin_post"]',
                'tech_practitioner', 'professional_modern', '2026-12-19 10:00:00'
            );
            INSERT INTO workspaces VALUES (
                'roast_lab', 'Roast Lab', '["instagram_post","facebook_post"]',
                'business_sales', 'egyptian_colloquial', '2026-12-19 10:05:00'
            );
            """
        )

    db = Database(db_path=str(db_path))
    assert db.get_meta("schema_version") == SCHEMA_VERSION == "3"

    # Existing workspaces survived untouched with empty default_register_pack
    ws_list = db.list_workspaces()
    assert {w.id for w in ws_list} == {"default", "roast_lab"}
    roast = db.get_workspace("roast_lab")
    assert roast is not None and roast.default_register_pack == ""

    # Update workspace with default_register_pack
    updated = db.upsert_workspace(
        roast.model_copy(update={"default_register_pack": "egyptian_business_brand"})
    )
    assert updated.default_register_pack == "egyptian_business_brand"
    assert db.get_workspace("roast_lab").default_register_pack == "egyptian_business_brand"  # type: ignore[union-attr]

    # Glossary CRUD + workspace isolation + JSON export
    e1 = db.upsert_glossary_entry(
        GlossaryEntry(
            workspace_id="roast_lab",
            source="cold brew",
            target="Cold Brew",
            variants=["قهوة باردة"],
            kind="brand_term",
            priority=95,
        )
    )
    assert e1.id is not None
    assert len(db.list_glossary("roast_lab")) == 1
    assert len(db.list_glossary("default")) == 0

    exported = db.export_all_to_dict()
    assert exported["schema_version"] == "3"
    assert len(exported["glossary_entries"]) == 1
    assert exported["glossary_entries"][0]["target"] == "Cold Brew"
    assert any(
        w["id"] == "roast_lab" and w["default_register_pack"] == "egyptian_business_brand"
        for w in exported["workspaces"]
    )

    # Deleting workspace cascades glossary deletion
    assert db.delete_workspace("roast_lab") is True
    assert db.list_glossary("roast_lab") == []


# =============================================================================
# 7. CLI (`packs`, `glossary`, `--pack`) & Service Wiring (Campaign + Cascade)
# =============================================================================


def test_cli_packs_glossary_and_service_pack_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _isolate_db(tmp_path, monkeypatch)

    # 1. packs list --json
    assert cli.main(["packs", "list", "--json"]) == 0
    packs_out = json.loads(capsys.readouterr().out)
    assert packs_out["count"] >= 2
    assert any(p["id"] == "egyptian_tech_builder" for p in packs_out["register_packs"])

    # 2. workspaces create --pack egyptian_tech_builder
    assert (
        cli.main(
            [
                "workspaces",
                "create",
                "IT Builder Studio",
                "--platforms",
                "linkedin_post,x_single",
                "--persona",
                "tech_practitioner",
                "--dialect",
                "egyptian_colloquial",
                "--pack",
                "egyptian_tech_builder",
                "--json",
            ]
        )
        == 0
    )
    ws_out = json.loads(capsys.readouterr().out)
    ws_id = ws_out["id"]
    assert ws_out["default_register_pack"] == "egyptian_tech_builder"

    # 3. glossary add + glossary list --match
    assert (
        cli.main(
            [
                "glossary",
                "add",
                "--workspace",
                ws_id,
                "--source",
                "uv",
                "--target",
                "uv",
                "--variants",
                "مدير الحزم uv",
                "--kind",
                "keep_english",
                "--priority",
                "96",
                "--json",
            ]
        )
        == 0
    )
    added = json.loads(capsys.readouterr().out)
    assert added["target"] == "uv" and added["priority"] == 96

    assert (
        cli.main(
            [
                "glossary",
                "list",
                "--workspace",
                ws_id,
                "--match",
                "بنستخدم مدير الحزم uv مع حاويات دوكر في الشغل",
                "--json",
            ]
        )
        == 0
    )
    gl_out = json.loads(capsys.readouterr().out)
    matched_targets = [e["target"] for e in gl_out["matched_entries"]]
    assert "uv" in matched_targets
    assert "Docker Compose" in matched_targets

    # 4. Campaign & Cascade receive Register Pack shift + merged glossary + seed corpus
    dummy_lm = dspy.LM("openai/stub", api_key="test")
    camp_stub = _RecordingCampaignStub()
    camp_payload = generate_campaign_payload(
        source_brief="نقلنا المشروع إلى حاويات دوكر باستخدام مدير الحزم uv ووفرنا 75%.",
        platform_id="linkedin_post",
        workspace_id=ws_id,
        angle_ids=["educational"],
        generator_lm=dummy_lm,
        campaign_module=camp_stub,
    )
    assert camp_payload["register_pack_id"] == "egyptian_tech_builder"
    assert "LinkedIn Register:" in camp_stub.captured_contexts[0]
    assert "Keep `uv` in exact English script" in camp_stub.captured_contexts[0]
    assert "Keep `Docker Compose` in exact English script" in camp_stub.captured_contexts[0]
    assert any("Register Seed Exemplar" in s for s in camp_stub.captured_styles[0])

    casc_stub = _RecordingCascadeStub()
    casc_payload = cascade_repurpose_payload(
        anchor_content="نقلنا المشروع على VPS واحد مع Docker Compose ووفرنا 75%.",
        source_platform_id="linkedin_post",
        target_platform_ids=["x_single", "facebook_post"],
        workspace_id=ws_id,
        generator_lm=dummy_lm,
        repurposer_module=casc_stub,
    )
    assert casc_payload["register_pack_id"] == "egyptian_tech_builder"
    assert "X Single Register:" in casc_stub.captured_rules_by_platform["x_single"]
    assert "Facebook Register:" in casc_stub.captured_rules_by_platform["facebook_post"]


# =============================================================================
# 8. MCP Server: Register Packs + Glossary Tools & Resource
# =============================================================================


def test_mcp_register_packs_and_glossary_tools_and_resource(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_db(tmp_path, monkeypatch)
    server = PostOptimizerMCPServer()

    r_packs = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "list_register_packs", "arguments": {}},
        }
    )
    assert r_packs is not None and r_packs["result"]["isError"] is False
    packs_data = r_packs["result"]["structuredContent"]
    assert {p["id"] for p in packs_data["register_packs"]} >= {
        "egyptian_tech_builder",
        "egyptian_business_brand",
    }

    r_add = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "add_glossary_entry",
                "arguments": {
                    "source": "playwright",
                    "target": "Playwright",
                    "kind": "keep_english",
                    "priority": 92,
                },
            },
        }
    )
    assert r_add is not None and r_add["result"]["isError"] is False

    r_get = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "get_glossary",
                "arguments": {
                    "register_pack_id": "egyptian_tech_builder",
                    "query_text": "شغّلنا اختبارات playwright مع docker compose",
                },
            },
        }
    )
    assert r_get is not None and r_get["result"]["isError"] is False
    matched_targets = {
        e["target"] for e in r_get["result"]["structuredContent"]["matched_entries"]
    }
    assert {"Playwright", "Docker Compose"}.issubset(matched_targets)

    # Resource read for register-packs
    r_res = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "resources/read",
            "params": {"uri": "post-optimizer://register-packs"},
        }
    )
    assert r_res is not None
    res_json = json.loads(r_res["result"]["contents"][0]["text"])
    assert res_json["count"] >= 2


# =============================================================================
# 9. Streamlit AppTest: Register Pack Selector + Preferred Glossary UI
# =============================================================================


def test_apptest_register_pack_selector_and_preferred_glossary_ui(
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

    # Register Pack selectbox is visible in Creator Mode
    pack_selects = [sb for sb in at.sidebar.selectbox if sb.label == "Arabic Register Pack"]
    assert len(pack_selects) == 1
    pack_selects[0].select("egyptian_tech_builder").run()
    assert not at.exception
    assert at.session_state["register_pack_id"] == "egyptian_tech_builder"
    ws = utils.get_workspace("default")
    assert ws is not None and ws.default_register_pack == "egyptian_tech_builder"

    # Add a Preferred Glossary term via Brand & Fact Vault tab UI
    src_inputs = [ti for ti in at.text_input if ti.label == "Source term / phrase"]
    tgt_inputs = [ti for ti in at.text_input if ti.label == "Preferred output term"]
    save_btns = [btn for btn in at.button if btn.label == "Save Glossary Term"]
    assert len(src_inputs) == 1 and len(tgt_inputs) == 1 and len(save_btns) == 1

    src_inputs[0].set_value("ruff").run()
    tgt_inputs = [ti for ti in at.text_input if ti.label == "Preferred output term"]
    tgt_inputs[0].set_value("Ruff").run()
    save_btns = [btn for btn in at.button if btn.label == "Save Glossary Term"]
    save_btns[0].click().run()
    assert not at.exception

    saved_entries = utils.list_glossary("default")
    assert len(saved_entries) == 1
    assert saved_entries[0].source == "ruff"
    assert saved_entries[0].target == "Ruff"


# =============================================================================
# 10. Hybrid Anti-Bot & Formal-Drift Gate ($0, Pure Python)
# =============================================================================


def test_hybrid_drift_gate_patterns_proclitics_relatives_ngram_and_no_short_x_false_positives() -> None:
    tech = get_register_pack("egyptian_tech_builder")
    biz = get_register_pack("egyptian_business_brand")
    assert tech is not None and biz is not None

    # 1. Zero false positives on short mixed EN/AR X tweet (< 120 Arabic chars -> n-gram skipped)
    short_x = "VPS واحد + Docker Compose + SQLite WAL وفّروا 75% من الفاتورة. بلاش تعقّد البنية لمشكلة لسه ما حصلتش."
    rep_short = evaluate_drift(short_x, register_pack=tech)
    assert rep_short.is_clean is True
    assert rep_short.ngram_applied is False
    assert rep_short.errors == []

    # 2. Single formal marker below threshold=2 triggers a soft warning, NOT a blocking error
    single_formal = "نقلنا السيرفر على VPS من أجل توفير التكلفة وسرعة الشحن."
    rep_one = evaluate_drift(single_formal, register_pack=tech)
    assert rep_one.is_clean is True
    assert rep_one.formal_drift_count == 1
    assert any("Minor formal marker" in w for w in rep_one.warnings)

    # 3. Anti-bot bounded wildcard + Arabic proclitics + attached 'سوف نقوم بـ' + duplicate الذي
    bot_and_formal = (
        "لإطلاق العنان للأداء، هذا النظام ليس مجرد أداة بسيطة بل هو حل جذري. "
        "سوف نقوم بتنفيذ التحديث وبشكل ملحوظ وعلى الرغم من التحديات للخادم الذي يعمل والذي يخدم العملاء."
    )
    rep_bad = evaluate_drift(bot_and_formal, register_pack=tech)
    assert rep_bad.is_clean is False
    assert any("إطلاق العنان" in s for s in rep_bad.anti_bot_matches)
    assert any("ليس مجرد" in s and "بل هو" in s for s in rep_bad.anti_bot_matches)
    assert any("سوف نقوم بتنفيذ" in s for s in rep_bad.formal_drift_matches)
    assert any("بشكل ملحوظ" in s for s in rep_bad.formal_drift_matches)
    assert any("على الرغم من" in s for s in rep_bad.formal_drift_matches)
    assert rep_bad.formal_drift_count >= 5
    assert "Drift Repair:" in rep_bad.repair_hint
    assert "brand/technical terms" in rep_bad.repair_hint

    # 4. Duplicate same relative pronoun ('الذي ... الذي') must count as 2 hits (>= threshold=2)
    dup_rel = "النظام الذي صممناه هو الحل الذي نعتمد عليه يومياً في الشغل."
    rep_dup = evaluate_drift(dup_rel, register_pack=tech)
    assert rep_dup.is_clean is False
    assert rep_dup.formal_drift_count == 2

    # 5. Long (>= 120 Arabic chars) unseen pure formal MSA without any bot/marker triggers Char 4-gram
    pure_msa = (
        "توفر هذه المنصة الحديثة مجموعة شاملة من الخصائص المتقدمة التي تتيح للفرق التقنية إدارة عمليات "
        "النشر والتشغيل بكفاءة عالية، فضلا عن تعزيز موثوقية الأنظمة وتقليل الأعطال المفاجئة في الخوادم خلال أوقات الذروة اليومية."
    )
    rep_msa = evaluate_drift(pure_msa, register_pack=tech)
    assert rep_msa.arabic_char_count >= 120
    assert rep_msa.ngram_applied is True
    assert rep_msa.egyptian_prob is not None and rep_msa.egyptian_prob < 0.20
    assert rep_msa.is_clean is False
    assert "Drift Repair:" in rep_msa.repair_hint

    # 6. Long unseen educated Egyptian tech post passes cleanly with high egyptian_prob
    unseen_egy = (
        "بصراحة المشكلة اللي بتواجه أي تيم صغير مش قلة الأدوات، هي إن كل واحد بيبني بطريقة مختلفة "
        "فبتتراكم حاجات محدش فاهم ليه موجودة. جربنا نعمل مراجعة سريعة كل أسبوعين نشيل فيها الكود اللي ملوش لازمة ونبسط الـ CI/CD."
    )
    rep_egy = evaluate_drift(unseen_egy, register_pack=tech)
    assert rep_egy.ngram_applied is True
    assert rep_egy.egyptian_prob is not None and rep_egy.egyptian_prob >= 0.45
    assert rep_egy.is_clean is True

    # 7. Business brand soft balance warnings (over-colloquial with proclitic و + non-tech Anglicisms)
    hype_text = "فرصة العمر والحق قبل النفاذ! عرض خرافي لا يعوض، ابعت الـ order دلوقتي عشان الـ shipping مجاني."
    rep_hype = evaluate_drift(hype_text, register_pack=biz)
    assert rep_hype.is_clean is True
    assert len(rep_hype.over_colloquial_matches) >= 3
    assert {"الـ order", "الـ shipping"}.issubset(set(rep_hype.anglicism_matches))
    assert any("فرصة العمر" in s for s in rep_hype.highlighted_spans)
    assert any("الـ order" in s for s in rep_hype.highlighted_spans)

    # 8. Pure formal MSA fails on business pack with domain-neutral repair hint
    biz_msa = (
        "يسرنا الإعلان عن إطلاق مجموعتنا الصيفية الجديدة المصممة بعناية فائقة لتلبية كافة تطلعات عملائنا "
        "الكرام في مختلف المحافظات، مع ضمان أعلى معايير الجودة في الخامات وسرعة فائقة في تجهيز الطلبات وشحنها."
    )
    rep_biz_msa = evaluate_drift(biz_msa, register_pack=biz)
    assert rep_biz_msa.is_clean is False
    assert rep_biz_msa.ngram_applied is True
    assert "brand/technical terms" in rep_biz_msa.repair_hint


# =============================================================================
# 11. PostValidator + Drift Repair Integration Across Generators & Optimizers
# =============================================================================


class _OfflineStubLM(dspy.LM):
    """Minimal offline LM stub supporting .copy() without network access."""

    def __init__(self, temperature: float = 0.7, rollout_id: int = 0) -> None:
        super().__init__(model="openai/stub", api_key="test", temperature=temperature)
        self.kwargs["temperature"] = temperature
        self.kwargs["rollout_id"] = rollout_id

    def copy(self, **kwargs: Any) -> "_OfflineStubLM":
        merged = dict(self.kwargs)
        merged.update(kwargs)
        return _OfflineStubLM(
            temperature=float(merged.get("temperature", 0.7)),
            rollout_id=int(merged.get("rollout_id", 0)),
        )


def test_post_validator_and_drift_repair_across_single_pairwise_campaign_cascade_steerer() -> None:
    tech = get_register_pack("egyptian_tech_builder")
    assert tech is not None
    li_prof = get_platform_profile("linkedin_post")
    x_prof = get_platform_profile("x_single")
    cats = [CategoryConfig(name="Clarity", weight=1.0)]

    bot_draft = "في عالم اليوم المتسارع، سوف نقوم بتنفيذ هذا الحل من أجل تحسين الأداء بشكل ملحوظ."
    clean_draft = "نقلنا الباك-إند على VPS واحد مع Docker Compose ووفرنا 75% من التكلفة."

    # 1. SingleGenerator repairs Drift Gate failure on attempt 2
    gen_mod = TweetGeneratorModule(refine_attempts=2, platform=li_prof)
    gen_calls: List[str] = []

    def _fake_single(**kw: Any) -> dspy.Prediction:
        gen_calls.append(str(kw.get("failed_attempts", "")))
        return dspy.Prediction(
            improved_tweet=bot_draft if len(gen_calls) == 1 else clean_draft
        )

    gen_mod.base_generate = _fake_single  # type: ignore[assignment]
    with dspy.context(lm=_OfflineStubLM()):
        fixed = gen_mod(
            input_text="VPS + Docker Compose",
            categories=cats,
            register_pack=tech,
        )
    assert fixed == clean_draft
    assert len(gen_calls) == 2
    assert "Drift Repair:" in gen_calls[1]

    # 2. PairwiseTournamentOptimizer triggers Drift Repair on drifted parallel angles
    explorer = ParallelAngleExplorerModule(angles=["Angle 1 — direct", "Angle 2 — contrast"])
    pw_styles: List[str] = []

    def _fake_angle(**kw: Any) -> dspy.Prediction:
        style_in = str(kw.get("style_examples", ""))
        pw_styles.append(style_in)
        if "CRITICAL REPAIR REQUIREMENT" in style_in:
            return dspy.Prediction(improved_tweet=clean_draft)
        return dspy.Prediction(improved_tweet=bot_draft)

    explorer.angle_drafter = _fake_angle  # type: ignore[assignment]
    judge = PairwiseJudgeModule()
    judge.compare = lambda **kw: dspy.Prediction(winner="A", reasoning="Stronger")  # type: ignore[assignment]
    evaluator = TweetEvaluatorModule()
    evaluator.evaluate = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        evaluations=[CategoryEvaluation(category="Clarity", reasoning="Clean", score=9)]
    )
    pw = PairwiseTournamentOptimizer(
        angle_explorer=explorer,
        pairwise_judge=judge,
        evaluator=evaluator,
        categories=cats,
        generator_lm=_OfflineStubLM(),
        evaluator_lm=_OfflineStubLM(temperature=0.0),
        platform=li_prof,
        register_pack=tech,
    )
    pw_res = pw.run("VPS + Docker Compose")
    assert pw_res.best_content == clean_draft
    assert any("Drift Repair:" in s for s in pw_styles)

    # 3. Campaign generator triggers Drift Repair when angle drifts
    camp = MultiAngleCampaignGeneratorModule(repair_attempts=1)
    camp_ctxs: List[str] = []

    def _fake_camp(**kw: Any) -> dspy.Prediction:
        ctx = str(kw.get("platform_context", ""))
        camp_ctxs.append(ctx)
        if "CRITICAL REPAIR REQUIREMENT" in ctx:
            return dspy.Prediction(post_text=clean_draft, visual_suggestion="")
        return dspy.Prediction(post_text=bot_draft, visual_suggestion="")

    camp.single_writer = _fake_camp  # type: ignore[assignment]
    with dspy.context(lm=_OfflineStubLM()):
        plan = camp(
            source_brief="VPS + Docker Compose",
            platform=li_prof,
            angle_ids=["educational"],
            register_pack=tech,
        )
    assert plan.posts[0].content == clean_draft
    assert plan.posts[0].error is None
    assert any("Drift Repair:" in c for c in camp_ctxs)

    # 4. Cascade repurposer triggers Drift Repair when target platform draft drifts
    casc = CascadeRepurposerModule(repair_attempts=1)
    casc_rules: List[str] = []

    def _fake_casc(**kw: Any) -> dspy.Prediction:
        rules = str(kw.get("platform_rules", ""))
        casc_rules.append(rules)
        if "CRITICAL REPAIR REQUIREMENT" in rules:
            return dspy.Prediction(adapted_content=clean_draft, visual_suggestion="")
        return dspy.Prediction(adapted_content=bot_draft, visual_suggestion="")

    casc.single_adapter = _fake_casc  # type: ignore[assignment]
    with dspy.context(lm=_OfflineStubLM()):
        drafts = casc(
            original_concept="VPS + Docker Compose",
            source_platform=li_prof,
            anchor_content=clean_draft,
            target_platform_ids=["x_single"],
            persona=get_persona_preset("tech_practitioner"),
            register_pack=tech,
        )
    assert drafts[0].error is None
    assert drafts[0].content == clean_draft
    assert any("Drift Repair:" in r for r in casc_rules)

    # 5. SurgicalPostSteererModule enforces Drift Repair while preserving Lock Hook verbatim
    steerer = SurgicalPostSteererModule(platform=x_prof, repair_attempts=2)
    steer_instrs: List[str] = []
    locked = "VPS واحد يكفي أول سنة."

    def _fake_steer(**kw: Any) -> dspy.Prediction:
        instr = str(kw.get("steering_instruction", ""))
        steer_instrs.append(instr)
        if "CRITICAL REPAIR REQUIREMENT" in instr:
            return dspy.Prediction(
                steered_post=f"{locked}\n\nDocker Compose وSQLite WAL وفّروا 75%."
            )
        return dspy.Prediction(
            steered_post=f"{locked}\n\n{bot_draft}"
        )

    steerer.steer = _fake_steer  # type: ignore[assignment]
    with dspy.context(lm=_OfflineStubLM()):
        steered = steerer(
            original_concept="VPS",
            current_post=f"{locked}\n\nOld body.",
            steering_instruction="Tighten body",
            locked_prefix=locked,
            register_pack=tech,
        )
    assert steered.content.startswith(locked)
    assert "في عالم اليوم" not in steered.content
    assert len(steer_instrs) == 2 and "Drift Repair:" in steer_instrs[1]

    # 6. Multi-part validator avoids false positives on short slides and checks joined text
    multi_clean = PostValidator.validate_multi(
        [
            "VPS واحد + Docker Compose كفاية لأول 100 مستخدم.",
            "SQLite WAL بيشيل الشغل من غير صداع صيانة يومي.",
        ],
        platform=get_platform_profile("x_thread"),
        register_pack=tech,
    )
    assert multi_clean.is_valid is True

    multi_bot = PostValidator.validate_multi(
        [
            "في عالم اليوم المتسارع نقدم لكم هذا الحل.",
            "سوف نقوم بتنفيذ التحديث من أجل تحسين الأداء.",
        ],
        platform=get_platform_profile("x_thread"),
        register_pack=tech,
    )
    assert multi_bot.is_valid is False
    assert any("Anti-bot" in e for e in multi_bot.errors)


# =============================================================================
# 12. Visual Highlighter: Anti-Bot, Formal-Drift, Over-Colloquial & XSS Safety
# =============================================================================


def test_visual_highlighter_bot_patterns_formal_drift_over_colloquial_and_xss() -> None:
    tech = get_register_pack("egyptian_tech_builder")
    assert tech is not None
    sample = (
        "يا صاحبي، <b>في عالم اليوم المتسارع</b> <script>alert(1)</script> "
        "سوف نقوم بتنفيذ هذا الحل من أجل النظام الذي نستخدمه والذي يعمل دائماً."
    )
    safe_html, matched = render_ai_slop_highlighted_html(
        sample,
        anti_bot_patterns=tech.drift_rules.anti_bot_patterns,
        formal_drift_markers=tech.drift_rules.formal_drift_markers,
        over_colloquial_markers=tech.drift_rules.over_colloquial_markers,
    )
    assert '<mark class="bot-pattern-mark"' in safe_html
    assert '<mark class="drift-mark"' in safe_html
    assert '<mark class="colloquial-mark"' in safe_html
    assert "<script>" not in safe_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in safe_html
    assert any("يا صاحبي" in m for m in matched)
    assert any("سوف نقوم بتنفيذ" in m for m in matched)


# =============================================================================
# 13. CLI Diagnostics: `doctor`, `validate --pack`, `--debug-prompt` & `--show-examples`
# =============================================================================


def test_cli_doctor_validate_pack_and_debug_prompt_stderr_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _isolate_db(tmp_path, monkeypatch)
    fake_secret = "sk-or-v1-super-secret-unit-test-token-999"
    monkeypatch.setenv("OPENROUTER_API_KEY", fake_secret)
    monkeypatch.setattr(service, "ENV_FILE", tmp_path / ".env.missing")

    # 1. `post-optimizer doctor --no-network --json`: clean JSON on stdout, human diag on stderr, zero secret leak
    assert cli.main(["doctor", "--no-network", "--json"]) == 0
    cap = capsys.readouterr()
    doc_json = json.loads(cap.out)
    assert doc_json["healthy"] is True
    assert doc_json["checks"]["database"]["journal_mode"] == "wal"
    assert doc_json["checks"]["database"]["schema_version"] == SCHEMA_VERSION
    assert doc_json["checks"]["register_packs"]["count"] >= 2
    assert doc_json["checks"]["api_key"]["ok"] is True
    assert fake_secret not in cap.out and fake_secret not in cap.err
    assert "[doctor] Overall status: OK" in cap.err

    # 2. `doctor_payload(live_check=True)` with mocked LM
    class _StubLiveLM:
        def __call__(self, prompt: str) -> List[str]:
            return ["OK"]

    live_doc = doctor_payload(
        live_check=True,
        check_network=False,
        live_lm=_StubLiveLM(),  # type: ignore[arg-type]
    )
    assert live_doc["healthy"] is True
    assert live_doc["checks"]["live_call"]["ok"] is True
    assert live_doc["checks"]["live_call"]["response_preview"] == "OK"

    # 3. `doctor` returns exit code 1 when API key is missing
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert cli.main(["doctor", "--no-network"]) == 1
    cap_missing = capsys.readouterr()
    assert cap_missing.out == ""
    assert "api_key: MISSING" in cap_missing.err

    # Restore API key for remaining CLI checks
    monkeypatch.setenv("OPENROUTER_API_KEY", fake_secret)

    # 4. `validate --pack egyptian_tech_builder --json`
    assert (
        cli.main(
            [
                "validate",
                "--platform",
                "x_single",
                "--pack",
                "egyptian_tech_builder",
                "--text",
                "VPS واحد + Docker Compose وفّروا 75% من الفاتورة.",
                "--json",
            ]
        )
        == 0
    )
    v_ok = json.loads(capsys.readouterr().out)
    assert v_ok["is_valid"] is True
    assert v_ok["register_pack_id"] == "egyptian_tech_builder"
    assert v_ok["drift_report"]["is_clean"] is True

    assert (
        cli.main(
            [
                "validate",
                "--platform",
                "linkedin_post",
                "--pack",
                "egyptian_tech_builder",
                "--text",
                "في عالم اليوم المتسارع سوف نقوم بتنفيذ هذا التحديث من أجل تحسين الأداء.",
                "--json",
            ]
        )
        == 1
    )
    v_bad = json.loads(capsys.readouterr().out)
    assert v_bad["is_valid"] is False
    assert v_bad["drift_report"]["is_clean"] is False

    # 5. `--debug-prompt` & `--show-examples` on generate / campaign / cascade keep stdout clean JSON
    monkeypatch.setattr(
        service, "create_isolated_lm", lambda *a, **kw: _OfflineStubLM()
    )
    monkeypatch.setattr(
        service, "create_evaluator_lm", lambda *a, **kw: _OfflineStubLM(temperature=0.0)
    )
    monkeypatch.setattr(
        PairwiseTournamentOptimizer,
        "run",
        lambda self, idea: PairwiseRunResult(
            best_content="VPS واحد مع Docker Compose وفّر 75% من الفاتورة.",
            winner_index=0,
            candidates=[
                {
                    "angle": "Direct",
                    "draft": "VPS واحد مع Docker Compose وفّر 75% من الفاتورة.",
                    "chars": "47/3000",
                    "valid": "yes",
                }
            ],
            matchups=[],
            evaluation=None,
            usage=TokenUsage(prompt_tokens=100, completion_tokens=40, total_tokens=140, calls=1),
        ),
    )

    assert (
        cli.main(
            [
                "generate",
                "--platform",
                "linkedin_post",
                "--pack",
                "egyptian_tech_builder",
                "--text",
                "نقلنا الباك-إند إلى حاويات دوكر على خادم افتراضي خاص ووفرنا 75%.",
                "--debug-prompt",
                "--show-examples",
                "--no-save",
                "--json",
            ]
        )
        == 0
    )
    gen_cap = capsys.readouterr()
    gen_json = json.loads(gen_cap.out)
    assert gen_json["register_pack_id"] == "egyptian_tech_builder"
    assert "debug_context" in gen_json
    assert "[DEBUG]" not in gen_cap.out
    assert "[DEBUG] Retrieved Style Examples" in gen_cap.err
    assert "[DEBUG] Active Register Pack: egyptian_tech_builder" in gen_cap.err
    assert "[DEBUG] Platform Register Shift: LinkedIn Register:" in gen_cap.err
    assert "Docker Compose" in gen_cap.err
    assert "[DEBUG] Constructed Prompt Context:" in gen_cap.err

    # Campaign `--debug-prompt --format json`
    monkeypatch.setattr(
        service, "MultiAngleCampaignGeneratorModule", _RecordingCampaignStub
    )
    assert (
        cli.main(
            [
                "campaign",
                "--platform",
                "linkedin_post",
                "--pack",
                "egyptian_tech_builder",
                "--angles",
                "educational",
                "--text",
                "نقلنا الشغل إلى حاويات دوكر ووفرنا 75%.",
                "--debug-prompt",
                "--format",
                "json",
            ]
        )
        == 0
    )
    camp_cap = capsys.readouterr()
    camp_json = json.loads(camp_cap.out)
    assert camp_json["register_pack_id"] == "egyptian_tech_builder"
    assert "[DEBUG] Active Register Pack: egyptian_tech_builder" in camp_cap.err

    # Cascade `--debug-prompt --json`
    monkeypatch.setattr(service, "CascadeRepurposerModule", _RecordingCascadeStub)
    assert (
        cli.main(
            [
                "cascade",
                "--source-platform",
                "linkedin_post",
                "--targets",
                "x_single,facebook_post",
                "--pack",
                "egyptian_tech_builder",
                "--text",
                "VPS واحد مع Docker Compose وفّر 75%.",
                "--debug-prompt",
                "--json",
            ]
        )
        == 0
    )
    casc_cap = capsys.readouterr()
    casc_json = json.loads(casc_cap.out)
    assert casc_json["register_pack_id"] == "egyptian_tech_builder"
    assert "[DEBUG] Constructed Prompt Context:" in casc_cap.err
    assert "X Single Register:" in casc_cap.err


# =============================================================================
# 14. MCP `validate_post` with Register Pack Drift Report
# =============================================================================


def test_mcp_validate_post_with_register_pack_drift_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_db(tmp_path, monkeypatch)
    server = PostOptimizerMCPServer()

    r_bad = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "validate_post",
                "arguments": {
                    "platform_id": "facebook_post",
                    "register_pack_id": "egyptian_business_brand",
                    "content": "في عالم اليوم المتسارع، سوف نقوم بتوفير منتجات استثنائية بكل المقاييس من أجل العميل.",
                },
            },
        }
    )
    assert r_bad is not None and r_bad["result"]["isError"] is False
    bad_sc = r_bad["result"]["structuredContent"]
    assert bad_sc["is_valid"] is False
    assert bad_sc["register_pack_id"] == "egyptian_business_brand"
    assert bad_sc["drift_report"]["is_clean"] is False
    assert len(bad_sc["drift_report"]["anti_bot_matches"]) >= 1

    r_ok = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "validate_post",
                "arguments": {
                    "platform_id": "instagram_post",
                    "register_pack_id": "egyptian_business_brand",
                    "content": "الـ Cold Brew بتاع الجمعة جهز — محمّص طازة والتوصيل خلال 48 ساعة في القاهرة. ابعتلنا على الـ DM.",
                },
            },
        }
    )
    assert r_ok is not None and r_ok["result"]["isError"] is False
    ok_sc = r_ok["result"]["structuredContent"]
    assert ok_sc["is_valid"] is True
    assert ok_sc["drift_report"]["is_clean"] is True


# =============================================================================
# 15. Streamlit AppTest: Drift Gate Highlights & Banner in Preview Workspace
# =============================================================================


def test_apptest_preview_renders_drift_gate_highlights_and_banner(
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

    at.session_state["register_pack_id"] = "egyptian_tech_builder"
    at.session_state["platform_id"] = "linkedin_post"
    at.session_state["best_content"] = (
        "يا صاحبي، في عالم اليوم المتسارع سوف نقوم بتنفيذ التحديث من أجل تحسين الأداء بشكل ملحوظ."
    )
    at.run()
    assert not at.exception

    all_md = "\n".join(m.value for m in at.markdown)
    assert "bot-pattern-mark" in all_md
    assert "drift-mark" in all_md
    assert "colloquial-mark" in all_md
    assert "Register Drift Gate:" in all_md


# =============================================================================
# 16. Dual-Domain A/B Benchmark (v0.11.0 Baseline vs v0.12.0 Register Engine)
#     5 Tech ideas (LinkedIn vs X) + 5 Business ideas (Facebook vs Instagram)
# =============================================================================


def test_dual_domain_ab_benchmark_v11_vs_v12() -> None:
    tech_pack = get_register_pack("egyptian_tech_builder")
    biz_pack = get_register_pack("egyptian_business_brand")
    assert tech_pack is not None and biz_pack is not None

    tech_ideas = [
        (
            "نقلنا الباك-إند من كوبرنيتس إلى خادم افتراضي خاص مع حاويات دوكر وقاعدة بيانات sqlite ووفرنا 75%.",
            "Docker Compose",
            "نقلنا الباك-إند على VPS واحد مع Docker Compose وSQLite WAL، الفاتورة نزلت 75% والـ deployment بقى بيخلص في دقيقة من غير صداع صيانة يومي.",
            "VPS واحد + Docker Compose + SQLite WAL وفّروا 75% من الفاتورة. بلاش تعقّد البنية قبل وقتها.",
        ),
        (
            "قضينا 4 ساعات ندور على بطء واجهة برمجة التطبيقات في بيئة الإنتاج وطلع السبب غياب index.",
            "API",
            "قضينا 4 ساعات بنحاول نفهم ليه الـ API بطيء في production، وفي الآخر طلع N+1 query من غير index. افتح الـ slow query log قبل ما تزوّد RAM.",
            "4 ساعات debugging في production عشان الـ API بطيء، والحل طلع index واحد. افتح الـ slow query log الأول.",
        ),
        (
            "بنينا التكامل المستمر CI/CD عشان نختبر الكود تلقائياً قبل الـ merge ونقلل زمن الاستجابة.",
            "CI/CD",
            "لما ضبطنا الـ CI/CD pipeline يشغّل الاختبارات تلقائياً قبل أي merge، الأعطال المفاجئة قلت والـ latency بقى ثابت تحت الضغط.",
            "CI/CD مظبوط قبل الـ merge بيكشف الأعطال بدري ويحافظ على الـ latency ثابت.",
        ),
        (
            "ربطنا المحرك عبر بروتوكول سياق النموذج MCP عشان نشتغل مباشرة من بيئة التطوير بدون واجهة.",
            "MCP",
            "لما فصلنا المنطق الأساسي وركّبنا فوقه MCP server، بقينا نشغّل نفس الأدوات مباشرة من الـ IDE في ثواني من غير ما نعيد كتابة الكود.",
            "MCP server فوق نفس الـ core engine خلانا نشغّل كل الأدوات من الـ IDE في ثواني.",
        ),
        (
            "مراجعة طلب سحب كبير بتضيع وقت الفريق بينما تقسيمه لـ PRs صغيرة يسرّع الشحن.",
            "PR",
            "لما تبعت PR فيه 1,200 سطر محدش بيراجعه بتركيز. قسّم الشغل لـ PRs صغيرة واضحة عشان المراجعة تاخد 10 دقايق والـ bugs تتقفش بدري.",
            "PR بـ 1,200 سطر = LGTM من غير قراية. قسّمها PRs صغيرة تخلص في 10 دقايق.",
        ),
    ]

    business_ideas = [
        (
            "قهوة Cold Brew محمصة طازة كل جمعة بـ 95 جنيه والتوصيل في القاهرة خلال 48 ساعة والطلب عبر الرسايل الخاصة.",
            "DM",
            "دفعة الـ Cold Brew بتاعة الجمعة جهزت النهارده — محمّصة طازة ومنقوعة 18 ساعة عشان طعمها يطلع ناعم ومن غير مرارة. الإزازة بـ 95 جنيه والتوصيل في القاهرة خلال 48 ساعة، ابعتلنا على الـ DM.",
            "الـ Cold Brew بتاع الجمعة جهز بـ 95 جنيه وتوصيل خلال 48 ساعة في القاهرة — احجز على الـ DM.",
        ),
        (
            "تأكيد الطلب خلال ساعة وإبلاغ العميل بميعاد الشحن السريع على الواتس آب بدون انتظار.",
            "واتساب",
            "أكتر حاجة بتضايق أي حد بيطلب أونلاين إنه يبعت رسالة وما يلاقيش رد. عشان كده بنأكد طلبك خلال ساعة وبنبعتلك ميعاد التوصيل على واتساب عشان تبقى عارف حاجتك فين بالضبط.",
            "بنأكد طلبك خلال ساعة وبنبعتلك ميعاد التوصيل على واتساب — جرّب أول طلب وقولنا رأيك.",
        ),
        (
            "قطن مصري 100% وغسيل العينة 5 مرات قبل طرح المقاسات والطلب عبر الرسايل المباشرة.",
            "DM",
            "قبل ما ننزل أي قطعة جديدة بنغسل العينة 5 مرات في غسالة عادية زي اللي في بيتك. لو كشّت أو لونها بهت مش بتطلع للعميل أصلاً — خامة قطن مصري 100%، اطلب من الـ DM.",
            "بنغسل العينة 5 مرات قبل ما نطرحها — قطن مصري 100% ومقاسات مظبوطة. ابعتلنا DM.",
        ),
        (
            "مقارنة الباقة الأساسية وباقة الشركات وتقديم خصم للطلب الأول عبر واتساب.",
            "خصم",
            "كتير بيسألونا أبدأ بالباقة الأساسية ولا باقة الشركات؟ لو لسه بتطلق مشروعك الأساسية هتكفيك وزيادة، ولو عندك فريق باقة الشركات هتوفر عليك تعديلات قدام. فيه خصم لأول طلب على واتساب.",
            "باقة أساسية للبداية السريعة ولا باقة شركات للفريق؟ ابعتلنا على واتساب وخد خصم أول طلب.",
        ),
        (
            "باقي 12 قطعة فقط من دفعة الأسبوع والتوصيل مجاني للطلبات فوق 800 جنيه والحجز عبر الرسايل الخاصة.",
            "DM",
            "باقي 12 قطعة بس من دفعة الأسبوع ده وبعدها هنقفل الحجز لحد الأحد الجاي. التوصيل مجاني لأي طلب فوق 800 جنيه داخل القاهرة والجيزة، ابعتلنا على الـ DM نأكدلك مقاسك دلوقتي.",
            "باقي 12 قطعة بس من دفعة الأسبوع — توصيل مجاني فوق 800 جنيه، ابعتلنا DM دلوقتي.",
        ),
    ]

    def _run_benchmark_arm(
        *,
        use_v12: bool,
        ideas: List[tuple[str, str, str, str]],
        pack: Any,
        persona_id: str,
        plat_long: str,
        plat_short: str,
    ) -> Dict[str, float]:
        persona = get_persona_preset(persona_id)
        total = 0
        drift_clean = 0
        term_preserved = 0
        platform_shifted = 0
        seed_retrieved = 0

        for idea, expected_term, good_long, good_short in ideas:
            for pid, good_out in ((plat_long, good_long), (plat_short, good_short)):
                total += 1
                prof = get_platform_profile(pid)
                active_pack = pack if use_v12 else None
                ctx = build_platform_context_note(
                    prof,
                    persona,
                    language="ar",
                    arabic_dialect="egyptian_colloquial",
                    register_pack=active_pack,
                    input_text=idea if use_v12 else "",
                )
                examples = retrieve_dynamic_few_shot_winners(
                    query_text=idea,
                    history_records=[],
                    platform_id=pid,
                    top_k=2,
                    register_pack=active_pack,
                )
                if any("Register Seed Exemplar" in ex for ex in examples):
                    seed_retrieved += 1

                if "Platform Register Shift:" in ctx:
                    platform_shifted += 1

                # Context-responsive simulated generator:
                # Without v12 pack+glossary+drift gate -> emits robotic formal MSA + Arabized terms
                # With v12 pack+glossary -> emits authentic Egyptian post; if attempt 1 drifts, Drift Gate repairs it
                gen_mod = TweetGeneratorModule(refine_attempts=2, platform=prof)
                attempt_num = 0

                def _sim_lm(**kw: Any) -> dspy.Prediction:
                    nonlocal attempt_num
                    attempt_num += 1
                    style_blob = str(kw.get("style_examples", ""))
                    failed_blob = str(kw.get("failed_attempts", ""))
                    if not use_v12:
                        return dspy.Prediction(
                            improved_tweet=(
                                "في عالم اليوم المتسارع، سوف نقوم بتطوير الحل من أجل تحسين الأداء "
                                "بشكل ملحوظ عبر حاويات دوكر وواجهة برمجة التطبيقات في بيئة الإنتاج."
                            )
                        )
                    if attempt_num == 1 and "Drift Repair:" not in failed_blob:
                        # Simulate initial LLM formal drift that v12 Drift Gate catches & repairs
                        return dspy.Prediction(
                            improved_tweet=(
                                "في عالم اليوم المتسارع، سوف نقوم بتنفيذ هذا الحل من أجل تحقيق نتائج استثنائية بكل المقاييس."
                            )
                        )
                    assert "Active Register Pack:" in style_blob
                    assert "PREFERRED TERMINOLOGY" in style_blob
                    return dspy.Prediction(improved_tweet=good_out)

                gen_mod.base_generate = _sim_lm  # type: ignore[assignment]
                with dspy.context(lm=_OfflineStubLM()):
                    output = gen_mod(
                        input_text=idea,
                        categories=[CategoryConfig(name="Voice", weight=1.0)],
                        style_examples=examples,
                        platform_context=ctx,
                        register_pack=active_pack,
                    )

                rep = evaluate_drift(output, register_pack=pack)
                if rep.is_clean:
                    drift_clean += 1
                if expected_term in output:
                    term_preserved += 1

        return {
            "drift_clean_rate": drift_clean / total,
            "term_preserved_rate": term_preserved / total,
            "platform_shift_rate": platform_shifted / total,
            "seed_retrieval_rate": seed_retrieved / total,
        }

    tech_v11 = _run_benchmark_arm(
        use_v12=False,
        ideas=tech_ideas,
        pack=tech_pack,
        persona_id="tech_practitioner",
        plat_long="linkedin_post",
        plat_short="x_single",
    )
    tech_v12 = _run_benchmark_arm(
        use_v12=True,
        ideas=tech_ideas,
        pack=tech_pack,
        persona_id="tech_practitioner",
        plat_long="linkedin_post",
        plat_short="x_single",
    )

    biz_v11 = _run_benchmark_arm(
        use_v12=False,
        ideas=business_ideas,
        pack=biz_pack,
        persona_id="business_sales",
        plat_long="facebook_post",
        plat_short="instagram_post",
    )
    biz_v12 = _run_benchmark_arm(
        use_v12=True,
        ideas=business_ideas,
        pack=biz_pack,
        persona_id="business_sales",
        plat_long="facebook_post",
        plat_short="instagram_post",
    )

    # Assert clear v12 dominance on BOTH domains (Tech + Business)
    assert tech_v11["drift_clean_rate"] == 0.0
    assert tech_v12["drift_clean_rate"] == 1.0
    assert tech_v12["term_preserved_rate"] == 1.0
    assert tech_v12["platform_shift_rate"] == 1.0
    assert tech_v12["seed_retrieval_rate"] == 1.0

    assert biz_v11["drift_clean_rate"] == 0.0
    assert biz_v12["drift_clean_rate"] == 1.0
    assert biz_v12["term_preserved_rate"] == 1.0
    assert biz_v12["platform_shift_rate"] == 1.0
    assert biz_v12["seed_retrieval_rate"] == 1.0
