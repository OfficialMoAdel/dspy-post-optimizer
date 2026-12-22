"""
Offline Phase 4 (Batch 1) verification tests for Register & Dialect Engine (v12):
- Zero Streamlit & zero scikit-learn dependency in core modules
- Pluggable Register Packs (egyptian_tech_builder + egyptian_business_brand + custom overrides)
- Pure-Python TF-IDF Cosine retrieval & Seed Corpus cold-start vs real user winner priority
- Preferred Glossary lexical matching (2-level merge, priority, inflections, Arabic norm, cap=5)
- Platform-Aware Register Shift & Conditional Policy in prompt context
- SQLite v2 -> v3 online migration (default_register_pack + glossary_entries) & JSON export
- CLI (`packs list`, `glossary list|add`, `--pack`) & MCP (`list_register_packs`, `get_glossary`, `add_glossary_entry`)
- Streamlit AppTest for Register Pack selector & Preferred Glossary UI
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

from post_optimizer import cli, utils
from post_optimizer.core.campaign import MultiAngleCampaignGeneratorModule
from post_optimizer.core.cascade import CascadeRepurposerModule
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
from post_optimizer.core.voice_learning import (
    compute_tfidf_cosine_scores,
    retrieve_dynamic_few_shot_winners,
)
from post_optimizer.db import SCHEMA_VERSION, Database
from post_optimizer.mcp_server import PostOptimizerMCPServer
from post_optimizer.models import (
    GlossaryEntry,
    OptimizationRecord,
)
from post_optimizer.platforms import (
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
)
from post_optimizer.service import (
    cascade_repurpose_payload,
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
