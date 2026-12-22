"""
Offline Phase 5.2 verification tests for Personal Dialect Pack Extractor:
- Pure Python architecture (zero Streamlit, zero scikit-learn in core/pack_extractor.py)
- Sample post parsing (`---`, blank-line blocks, deduplication, minimum-3 guard)
- Deterministic `$0` dialect/warmth detection (Egyptian tech, Gulf, Levantine, Formal MSA)
  and recurring English/brand code-switching glossary extraction
- DSPy LLM-enriched extraction (`use_ai=True`) + safe deterministic fallback on LM failure
- Atomic custom pack persistence, path-traversal defense, bundled pack protection
- Service, CLI (`packs extract`, `packs list`, `packs delete`), MCP (`extract_personal_pack`),
  and Streamlit AppTest (extract -> auto-bind to workspace -> active in sidebar -> delete)
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import dspy
import pytest
from streamlit.testing.v1 import AppTest

from post_optimizer import cli, utils
from post_optimizer.core import register_packs as rp_mod
from post_optimizer.core.pack_extractor import (
    PersonalDialectExtractorModule,
    detect_dialect_and_warmth,
    extract_and_save_personal_pack,
    extract_code_switching_glossary,
    parse_sample_posts,
)
from post_optimizer.core.register_packs import (
    delete_custom_register_pack,
    get_register_pack,
    list_custom_register_pack_ids,
    list_register_packs,
    slugify_pack_id,
    validate_pack_id,
)
from post_optimizer.mcp_server import MCP_TOOLS, PostOptimizerMCPServer

APP_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py"
)

EGYPTIAN_TECH_SAMPLES = """
أغلب الفرق الصغيرة بتضيع وقتها في تعقيد Kubernetes قبل ما ييجي أول 100 مستخدم.
نقلنا الشغل على VPS واحد مع Docker Compose وSQLite WAL والفاتورة نزلت 75%.

---

قضينا 4 ساعات debugging في production عشان الـ API بطيء، وفي الآخر طلع N+1 query من غير index.
افتح الـ slow query log الأول قبل ما تزوّد RAM أو Redis.

---

اللي فرق معانا فعلاً إننا فصلنا الـ core engine عن الواجهة وشغّلنا CI/CD مع Docker Compose وFastAPI بسهولة خالص.
""".strip()

GULF_SAMPLES = [
    "ترى العميل ما يدور 20 ميزة في أول يوم — يبي حل واضح لمشكلته الحين مع SaaS بسيط.",
    "نقلنا السيرفر على VPS واحد مع Docker Compose، والفاتورة نزلت 75% والـ deployment الحين يخلص بأقل من دقيقة.",
    "عشان كذا نأكد طلبك خلال ساعة ونرسل لك موعد التوصيل داخل الرياض على واتساب أو DM.",
]

LEVANTINE_SAMPLES = [
    "كتير ناس بيسألونا شو يلي بيفرق بالباقة الأساسية؟ إذا لسه عم تطلق مشروعك الأساسية بتكفيك وزيادة.",
    "أكتر شي بيضايق أي حدا بيطلب أونلاين مش السعر — هو إنه يبعت رسالة ويضل ناطر يومين. عشان هيك بنأكد طلبك خلال ساعة.",
    "دفعة القهوة الجديدة جهزت هلا والتوصيل داخل عمّان خلال 24 ساعة — ابعتلنا على الـ DM أو واتساب.",
]


def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "phase5_pdp.db"
    custom_packs_dir = tmp_path / "register_packs"
    monkeypatch.setattr(utils, "DB_FILE", str(db_path))
    monkeypatch.setattr(rp_mod, "REGISTER_PACKS_DIR", str(custom_packs_dir))
    return custom_packs_dir


# =============================================================================
# 1. Pure Python Architecture: Zero Streamlit & Zero scikit-learn
# =============================================================================


def test_pack_extractor_imports_without_streamlit_or_sklearn() -> None:
    script = (
        "import sys\n"
        "import post_optimizer.core.pack_extractor\n"
        "import post_optimizer.core.register_packs\n"
        "assert 'streamlit' not in sys.modules, 'streamlit leaked into pack_extractor!'\n"
        "assert 'sklearn' not in sys.modules, 'sklearn leaked into pack_extractor!'\n"
        "print('PACK_EXTRACTOR_PURE_CLEAN')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PACK_EXTRACTOR_PURE_CLEAN" in proc.stdout


# =============================================================================
# 2. Sample Parsing, Dialect/Warmth Detection & Code-Switching Glossary
# =============================================================================


def test_parse_samples_dialect_detection_and_glossary_extraction() -> None:
    parsed = parse_sample_posts(EGYPTIAN_TECH_SAMPLES)
    assert len(parsed) == 3

    # Duplicate sample deduplication + minimum-3 guard
    with pytest.raises(ValueError, match="at least 3"):
        PersonalDialectExtractorModule()(
            pack_name="Too Few",
            samples=["بوست واحد طويل كفاية للاختبار.", "بوست تاني طويل كفاية للاختبار."],
            use_ai=False,
        )

    # Egyptian tech detection
    eg_dialect, eg_warmth, eg_diag = detect_dialect_and_warmth(parsed)
    assert eg_dialect == "egyptian_colloquial"
    assert eg_warmth == "educated_egyptian"
    assert eg_diag["domain"] == "tech_it"

    # Gulf detection
    gulf_dialect, gulf_warmth, _ = detect_dialect_and_warmth(GULF_SAMPLES)
    assert gulf_dialect == "gulf_colloquial"
    assert gulf_warmth in ("educated_egyptian", "warm_brand")

    # Levantine detection
    lev_dialect, lev_warmth, _ = detect_dialect_and_warmth(LEVANTINE_SAMPLES)
    assert lev_dialect == "levantine_colloquial"
    assert lev_warmth == "warm_brand"

    # Code-switching English glossary extraction (deduplicates sub-tokens of compound phrases)
    gl_entries = extract_code_switching_glossary(parsed)
    targets = {e.target for e in gl_entries}
    assert {
        "Docker Compose",
        "SQLite WAL",
        "VPS",
        "API",
        "FastAPI",
        "CI/CD",
        "Kubernetes",
        "Redis",
    }.issubset(targets)
    assert not ({"Docker", "Compose", "SQLite", "WAL"} & targets)
    assert all(e.kind == "keep_english" for e in gl_entries)


# =============================================================================
# 3. Deterministic ($0) & AI-Enriched Extraction + Safe Fallback + Atomic Save
# =============================================================================


def test_extract_and_save_personal_pack_heuristic_ai_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_dir = _isolate_env(tmp_path, monkeypatch)

    # Path traversal & invalid pack IDs rejected deterministically
    with pytest.raises(ValueError):
        validate_pack_id("../evil_pack")
    with pytest.raises(ValueError):
        validate_pack_id("bad/slash")
    assert slugify_pack_id("صوتي الشخصي").startswith("personal_")

    # 1. Zero-cost heuristic extraction
    res_heur = extract_and_save_personal_pack(
        pack_name="Cairo Founder Voice",
        samples_or_raw_text=EGYPTIAN_TECH_SAMPLES,
        default_platform_id="linkedin_post",
        use_ai=False,
        custom_dir=str(custom_dir),
    )
    assert res_heur.used_ai is False
    assert res_heur.pack.id == "personal_cairo_founder_voice"
    assert res_heur.detected_dialect == "egyptian_colloquial"
    assert len(res_heur.pack.seed_corpus) == 3
    assert len(res_heur.pack.glossary) >= 5
    assert Path(res_heur.saved_path).is_file()
    assert res_heur.pack.id in list_custom_register_pack_ids(custom_dir=str(custom_dir))

    loaded = get_register_pack(res_heur.pack.id, custom_dir=str(custom_dir))
    assert loaded is not None and loaded.name == "Cairo Founder Voice"
    assert "linkedin_post" in loaded.platform_register_shifts

    # 2. AI-enriched extraction with offline stubbed extractor
    ai_mod = PersonalDialectExtractorModule()
    ai_mod.extractor = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        dialect="egyptian_colloquial",
        warmth_level="educated_egyptian",
        description="Direct Egyptian systems-engineer voice grounded in real production trade-offs.",
        style_rules=[
            "ابدأ بالمشكلة الواقعية في أول سطر بدون مقدمات.",
            "احفظ المصطلحات التقنية بالإنجليزية بدون تعريب.",
            "اختم بقاعدة عملية قصيرة.",
        ],
        code_switching_policy="Keep Docker Compose, FastAPI, SQLite WAL, and VPS in English.",
        glossary_items=[
            "fastapi -> FastAPI | keep_english | 96",
            "slow query -> slow query log | keep_english | 90",
        ],
        reconstructed_inputs=[
            "نقل الباك-إند من Kubernetes إلى VPS واحد مع Docker Compose",
            "تشخيص بطء API ومشكلة N+1 query في production",
            "فصل المنطق الأساسي عن الواجهة وتشغيل CI/CD",
        ],
    )
    res_ai = extract_and_save_personal_pack(
        pack_name="AI Enriched Cairo Voice",
        samples_or_raw_text=EGYPTIAN_TECH_SAMPLES,
        use_ai=True,
        extractor_module=ai_mod,
        custom_dir=str(custom_dir),
    )
    assert res_ai.used_ai is True
    assert "systems-engineer" in res_ai.pack.description
    assert len(res_ai.pack.style_rules) == 3
    assert "تشخيص بطء API" in res_ai.pack.seed_corpus[1].input_text
    assert any(g.target == "FastAPI" and g.priority == 96 for g in res_ai.pack.glossary)

    # 3. Graceful fallback when LLM raises an error (common on flaky free endpoints)
    broken_mod = PersonalDialectExtractorModule()

    def _boom(**kw: Any) -> Any:
        raise RuntimeError("Simulated 429 rate limit")

    broken_mod.extractor = _boom  # type: ignore[assignment]
    res_fb = extract_and_save_personal_pack(
        pack_name="Fallback Voice",
        samples_or_raw_text=GULF_SAMPLES,
        use_ai=True,
        extractor_module=broken_mod,
        custom_dir=str(custom_dir),
    )
    assert res_fb.used_ai is False
    assert res_fb.detected_dialect == "gulf_colloquial"
    assert any("fell back" in w for w in res_fb.warnings)
    assert Path(res_fb.saved_path).is_file()

    # 4. Bundled packs cannot be deleted via delete_custom_register_pack
    assert delete_custom_register_pack("egyptian_tech_builder", custom_dir=str(custom_dir)) is False
    assert delete_custom_register_pack(res_heur.pack.id, custom_dir=str(custom_dir)) is True
    assert get_register_pack(res_heur.pack.id, custom_dir=str(custom_dir)) is None


# =============================================================================
# 4. CLI (`packs extract|list|delete`) & MCP (`extract_personal_pack`)
# =============================================================================


def test_cli_and_mcp_personal_pack_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _isolate_env(tmp_path, monkeypatch)

    sample_file = tmp_path / "my_posts.md"
    sample_file.write_text(EGYPTIAN_TECH_SAMPLES, encoding="utf-8")

    # 1. CLI `packs extract --file ... --bind-workspace --json`
    assert (
        cli.main(
            [
                "packs",
                "extract",
                "--name",
                "Mo Builder Voice",
                "--file",
                str(sample_file),
                "--platform",
                "linkedin_post",
                "--bind-workspace",
                "--json",
            ]
        )
        == 0
    )
    ext_out = json.loads(capsys.readouterr().out)
    pack_id = ext_out["pack"]["id"]
    assert pack_id == "personal_mo_builder_voice"
    assert ext_out["bound_workspace_id"] == "default"
    ws = utils.get_workspace("default")
    assert ws is not None and ws.default_register_pack == pack_id

    # 2. CLI `packs list --json` shows custom pack flagged `is_custom: true`
    assert cli.main(["packs", "list", "--json"]) == 0
    list_out = json.loads(capsys.readouterr().out)
    custom_entry = next(p for p in list_out["register_packs"] if p["id"] == pack_id)
    assert custom_entry["is_custom"] is True

    # 3. CLI `packs delete <pack_id> --json`
    assert cli.main(["packs", "delete", pack_id, "--json"]) == 0
    del_out = json.loads(capsys.readouterr().out)
    assert del_out["deleted"] is True

    # 4. MCP `extract_personal_pack` tool
    assert "extract_personal_pack" in {t["name"] for t in MCP_TOOLS}
    server = PostOptimizerMCPServer()
    r_ext = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "extract_personal_pack",
                "arguments": {
                    "pack_name": "Levantine Studio Voice",
                    "samples": LEVANTINE_SAMPLES,
                    "bind_workspace": True,
                },
            },
        }
    )
    assert r_ext is not None and r_ext["result"]["isError"] is False
    sc = r_ext["result"]["structuredContent"]
    assert sc["detected_dialect"] == "levantine_colloquial"
    assert sc["bound_workspace_id"] == "default"
    assert sc["pack"]["id"] in {p.id for p in list_register_packs()}


# =============================================================================
# 5. Streamlit AppTest: Extract Personal Dialect Pack -> Auto-Bind -> Delete
# =============================================================================


def test_apptest_extract_personal_dialect_pack_and_auto_bind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_env(tmp_path, monkeypatch)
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

    name_input = next(ti for ti in at.text_input if ti.key == "pdp_name_default")
    samples_area = next(ta for ta in at.text_area if ta.key == "pdp_samples_default")
    name_input.set_value("My Cairo Tech Voice").run()
    samples_area = next(ta for ta in at.text_area if ta.key == "pdp_samples_default")
    samples_area.set_value(EGYPTIAN_TECH_SAMPLES).run()

    extract_btn = next(btn for btn in at.button if btn.key == "pdp_extract_btn_default")
    extract_btn.click().run()
    assert not at.exception

    expected_id = "personal_my_cairo_tech_voice"
    assert at.session_state["register_pack_id"] == expected_id
    ws = utils.get_workspace("default")
    assert ws is not None and ws.default_register_pack == expected_id
    assert get_register_pack(expected_id) is not None

    # Delete the custom pack from the Saved custom packs list
    del_btn = next(btn for btn in at.button if btn.key == f"pdp_del_{expected_id}")
    del_btn.click().run()
    assert not at.exception
    assert get_register_pack(expected_id) is None
