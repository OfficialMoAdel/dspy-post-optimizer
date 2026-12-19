"""Offline Phase 3 (Batch 1) verification tests for Zero-Friction Content Ingest:
- Zero Streamlit dependency in core/ingest.py
- Strict SSRF protection (blocks localhost, private IPs, metadata IPs, non-http schemes, DNS rebinding)
- Web article HTML extraction, GitHub repository API + README ingestion, YouTube title + captions ingestion
- Obsidian Markdown ingestion (YAML frontmatter, #tags, [[wikilinks]], %%comments%%, callouts)
- Pure-Python PDF FlateDecode BT/ET text extraction (zero extra PDF library needed)
- Deterministic + optional DSPy LLM fact extraction mapped to Fact Vault categories
- Streamlit AppTest verifying Ingest panel -> Save facts to SQLite Fact Vault & Send to Studio/Campaign
"""

import base64
import json
import subprocess
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import dspy
import pytest
from streamlit.testing.v1 import AppTest

from post_optimizer import utils
from post_optimizer.constants import DEFAULT_WORKSPACE_ID
from post_optimizer.core.ingest import (
    FactExtractorModule,
    IngestError,
    detect_url_source_type,
    enrich_ingest_with_lm,
    extract_facts_deterministic,
    extract_html_article,
    ingest_markdown_text,
    ingest_pdf_bytes,
    ingest_uploaded_file,
    ingest_url,
    validate_public_url,
)
from post_optimizer.models import IngestedFactCandidate, IngestResult

APP_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py"
)


def _mk_url(scheme: str, host: str, path: str = "") -> str:
    return f"{scheme}://{host}{path}"


def _public_dns_resolver(host: str, port: int):
    return [(2, 1, 6, "", ("93.184.216.34", port))]


def _private_dns_resolver(host: str, port: int):
    return [(2, 1, 6, "", ("169.254.169.254", port))]


class StubLM(dspy.BaseLM):
    def __init__(self) -> None:
        super().__init__(model="openrouter/stub/model", temperature=0.0)
        self.history: List[dict] = []

    def copy(self, **kwargs: Any) -> "StubLM":
        return StubLM()

    def forward(self, prompt=None, messages=None, **kwargs):
        raise AssertionError("StubLM must stay offline")


def _build_minimal_flate_pdf(lines: List[str]) -> bytes:
    """Create a valid minimal PDF containing a zlib-compressed FlateDecode text stream."""
    bt_ops = ["BT", "/F1 12 Tf", "72 720 Td"]
    for idx, ln in enumerate(lines):
        escaped = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx > 0:
            bt_ops.append("0 -16 Td")
        bt_ops.append(f"({escaped}) Tj")
    bt_ops.append("ET")
    compressed = zlib.compress("\n".join(bt_ops).encode("latin-1"))
    return (
        b"%PDF-1.4\n1 0 obj\n<< /Length "
        + str(len(compressed)).encode("ascii")
        + b" /Filter /FlateDecode >>\nstream\n"
        + compressed
        + b"\nendstream\nendobj\n%%EOF\n"
    )


# =============================================================================
# 1. Zero Streamlit Dependency
# =============================================================================


def test_ingest_module_imports_without_streamlit() -> None:
    script = (
        "import sys\n"
        "import post_optimizer.core.ingest\n"
        "assert 'streamlit' not in sys.modules, 'streamlit leaked into ingest!'\n"
        "print('INGEST_CLEAN')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "INGEST_CLEAN" in proc.stdout


# =============================================================================
# 2. SSRF Protection
# =============================================================================


@pytest.mark.parametrize(
    "scheme,host,path",
    [
        ("file", "", "/etc/passwd"),
        ("ftp", "93.184.216.34", "/data.txt"),
        ("http", "localhost:8000", "/admin"),
        ("http", "127.0.0.1", "/secret"),
        ("http", "10.0.0.5", "/internal"),
        ("http", "192.168.1.1", "/router"),
        ("http", "169.254.169.254", "/latest/meta-data/"),
        ("http", "service.internal", "/api"),
        ("http", "printer.local", "/"),
    ],
)
def test_validate_public_url_blocks_ssrf_targets(
    scheme: str, host: str, path: str
) -> None:
    bad_url = _mk_url(scheme, host, path)
    with pytest.raises(IngestError):
        validate_public_url(bad_url, resolver=_public_dns_resolver)


def test_validate_public_url_blocks_empty_and_dns_rebinding() -> None:
    with pytest.raises(IngestError):
        validate_public_url("", resolver=_public_dns_resolver)

    with pytest.raises(IngestError, match="non-public IP"):
        validate_public_url(
            _mk_url("https", "rebind.unit.invalid", "/article"),
            resolver=_private_dns_resolver,
        )


# =============================================================================
# 3. URL Ingestion: Web Article, GitHub Repo, & YouTube Captions (Fully Offline)
# =============================================================================


def test_ingest_web_article_strips_chrome_and_extracts_facts() -> None:
    sample_html = """
    <html>
      <head>
        <title>Single VPS Deployment Playbook</title>
        <meta name="description" content="Cut cloud bills by 80% with Docker Compose.">
        <style>.hidden { display: none; }</style>
        <script>console.log("ignore me");</script>
      </head>
      <body>
        <nav>Home | Pricing | Login</nav>
        <article>
          <h1>Single VPS Deployment Playbook</h1>
          <p>Built for founders and indie developers who ship fast.</p>
          <ul>
            <li>Pro starter VPS costs $12/month with automatic HTTPS via Traefik.</li>
            <li>Reply DM for our free Docker Compose checklist.</li>
          </ul>
        </article>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """

    def fake_get(url: str, **kwargs):
        return SimpleNamespace(
            status_code=200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            content=sample_html.encode("utf-8"),
        )

    title, desc, body = extract_html_article(sample_html)
    assert title == "Single VPS Deployment Playbook"
    assert "80%" in desc
    assert "console.log" not in body
    assert "Copyright 2026" not in body

    res = ingest_url(
        _mk_url("https", "blog.unit.invalid", "/vps-playbook"),
        http_get=fake_get,
        resolver=_public_dns_resolver,
    )
    assert res.source_type == "article"
    assert res.title == "Single VPS Deployment Playbook"
    categories = {f.category for f in res.extracted_facts}
    assert "Pricing & Offers" in categories
    assert "Target Audience" in categories
    assert "Links & Contacts / DM" in categories


def test_ingest_github_repo_extracts_metadata_and_readme() -> None:
    gh_url = _mk_url("https", "github.com", "/acme/fast-cache")
    assert detect_url_source_type(gh_url) == "github"

    readme_md = (
        "# FastCache\n\n"
        "- Built for developers needing sub-2ms local caching.\n"
        "- Free tier forever; Pro cloud sync is $19/month.\n"
    )
    encoded_readme = base64.b64encode(readme_md.encode("utf-8")).decode("ascii")

    def fake_get(url: str, **kwargs):
        if url.endswith("/readme"):
            payload = {"content": encoded_readme, "encoding": "base64"}
        else:
            payload = {
                "full_name": "acme/fast-cache",
                "description": "Zero-dependency local SQLite cache engine",
                "language": "Python",
                "stargazers_count": 4200,
                "homepage": _mk_url("https", "fastcache.unit.invalid"),
                "topics": ["python", "sqlite", "performance"],
            }
        return SimpleNamespace(
            status_code=200,
            headers={"Content-Type": "application/json"},
            content=json.dumps(payload).encode("utf-8"),
        )

    res = ingest_url(gh_url, http_get=fake_get, resolver=_public_dns_resolver)
    assert res.source_type == "github"
    assert res.title == "acme/fast-cache"
    assert "python" in res.tags
    assert "4,200" in res.raw_text
    assert any("$19/month" in f.content for f in res.extracted_facts)


def test_ingest_youtube_extracts_title_description_and_timedtext_captions() -> None:
    yt_url = _mk_url("https", "youtu.be", "/dQw4w9WgXcQ")
    assert detect_url_source_type(yt_url) == "youtube"

    caption_url = _mk_url(
        "https", "captions.unit.invalid", "/timedtext?v=dQw4w9WgXcQ&lang=en"
    )
    watch_html = (
        "<html><head><title>SQLite WAL Deep Dive - YouTube</title></head><body>"
        '<script>var x = {"shortDescription":"Learn SQLite WAL for 50k writes/day.",'
        f'"captionTracks":[{{"languageCode":"en","baseUrl":"{caption_url}"}}]}};</script>'
        "</body></html>"
    )
    timedtext_xml = (
        "<transcript>"
        '<text start="0.0" dur="3.0">Welcome back! Today we benchmark SQLite WAL mode.</text>'
        '<text start="3.0" dur="4.0">It handles 50k writes per day on a $10 VPS.</text>'
        "</transcript>"
    )

    def fake_get(url: str, **kwargs):
        if "captions.unit.invalid" in url:
            return SimpleNamespace(
                status_code=200,
                headers={"Content-Type": "text/xml"},
                content=timedtext_xml.encode("utf-8"),
            )
        return SimpleNamespace(
            status_code=200,
            headers={"Content-Type": "text/html"},
            content=watch_html.encode("utf-8"),
        )

    res = ingest_url(yt_url, http_get=fake_get, resolver=_public_dns_resolver)
    assert res.source_type == "youtube"
    assert res.title == "SQLite WAL Deep Dive"
    assert res.metadata["has_transcript"] is True
    assert "50k writes per day" in res.raw_text
    assert res.warnings == []


# =============================================================================
# 4. Obsidian Markdown & Pure-Python PDF Ingestion
# =============================================================================


def test_ingest_obsidian_note_resolves_frontmatter_wikilinks_tags_and_comments() -> None:
    obsidian_md = """---
title: Roast Lab Summer Menu
tags: [coffee, cairo-brand]
---
%% internal draft comment should vanish %%
> [!tip] Launch Rule
> Mention our [[Cold Brew Recipe|signature cold brew]] and [[Cairo Delivery]].

- Cold brew 95 EGP with 20% off every Friday #offers
- Order via WhatsApp or DM for 48h delivery in Cairo.
"""
    res = ingest_markdown_text(obsidian_md, filename="summer_menu.md")
    assert res.source_type == "obsidian"
    assert res.title == "Roast Lab Summer Menu"
    assert "coffee" in res.tags and "offers" in res.tags
    assert "internal draft comment" not in res.raw_text
    assert "signature cold brew" in res.raw_text
    assert "Cairo Delivery" in res.raw_text
    assert "[[" not in res.raw_text
    assert any(
        f.category == "Pricing & Offers" and "95 EGP" in f.content
        for f in res.extracted_facts
    )
    assert any(f.category == "Links & Contacts / DM" for f in res.extracted_facts)


def test_ingest_pdf_pure_python_flatedecode_and_llm_enrichment() -> None:
    pdf_bytes = _build_minimal_flate_pdf(
        [
            "Roast Lab Product Catalog 2026",
            "Cold Brew Bottle 250ml - 95 EGP per bottle",
            "Built for busy founders and remote teams in Cairo.",
            "Order via WhatsApp DM for 48h doorstep delivery.",
        ]
    )
    res = ingest_uploaded_file("catalog.pdf", pdf_bytes)
    assert res.source_type == "pdf"
    assert "Roast Lab Product Catalog 2026" in res.raw_text
    assert "95 EGP" in res.raw_text
    assert any(f.category == "Pricing & Offers" for f in res.extracted_facts)

    with pytest.raises(IngestError):
        ingest_pdf_bytes(b"", filename="empty.pdf")

    extractor = FactExtractorModule()
    extractor.extract = lambda **kw: dspy.Prediction(  # type: ignore[assignment]
        brief_summary="Roast Lab Cairo offers 250ml cold brew at 95 EGP with 48h DM delivery.",
        fact_lines=[
            "[Pricing & Offers] Cold Brew 250ml is 95 EGP.",
            "[Links & Contacts / DM] Order via WhatsApp DM.",
        ],
    )
    enriched = enrich_ingest_with_lm(res, lm=StubLM(), extractor=extractor)
    assert "95 EGP" in enriched.summary
    assert len(enriched.extracted_facts) == 2
    assert enriched.extracted_facts[0].category == "Pricing & Offers"

    ar_summary, ar_facts = extract_facts_deterministic(
        "خصم 20% على القهوة المختصة بسعر 95 جنيه.\nلأصحاب المشاريع والعمل الحر.\nتواصل معنا عبر واتساب للطلب."
    )
    assert "95 جنيه" in ar_summary
    assert {f.category for f in ar_facts} >= {
        "Pricing & Offers",
        "Target Audience",
        "Links & Contacts / DM",
    }


# =============================================================================
# 5. Streamlit AppTest: Ingest Panel -> Save Facts to Vault & Send to Studio/Campaign
# =============================================================================


def _mock_catalog(free_only: bool = False) -> Dict[str, str]:
    return {"🆓 Stub Free Model [stub/free:free]": "openrouter/stub/free:free"}


def test_apptest_ingest_panel_saves_facts_and_transfers_brief(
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

    at.session_state["last_ingest_result"] = IngestResult(
        source_type="obsidian",
        source_ref="product_sheet.md",
        title="Roast Lab Cold Brew",
        raw_text="Cold brew 95 EGP. Order via DM.",
        summary="Roast Lab Cold Brew — 95 EGP, order via DM.",
        tags=["coffee"],
        extracted_facts=[
            IngestedFactCandidate(
                category="Pricing & Offers", content="Cold brew 95 EGP every Friday."
            ),
            IngestedFactCandidate(
                category="Links & Contacts / DM", content="Order via DM."
            ),
        ],
    )
    at.run()
    assert not at.exception

    save_facts_btn = next(b for b in at.button if b.key == "ingest_save_facts_btn")
    save_facts_btn.click().run()
    assert not at.exception
    saved_facts = utils.list_facts(DEFAULT_WORKSPACE_ID)
    assert len(saved_facts) == 2
    assert any("95 EGP" in f.content for f in saved_facts)

    use_studio_btn = next(b for b in at.button if b.key == "ingest_send_studio_btn")
    use_studio_btn.click().run()
    assert not at.exception
    assert "Roast Lab Cold Brew" in at.session_state["main_text_input"]

    send_camp_btn = next(b for b in at.button if b.key == "ingest_send_campaign_btn")
    send_camp_btn.click().run()
    assert not at.exception
    assert "Roast Lab Cold Brew" in at.session_state["campaign_brief_input"]
