# DSPy Social Content Optimizer (`dspy-post-optimizer` v0.14.0)

> 🌐 **Language:** **English** | [العربية](./README.ar.md)

An end-to-end social media content optimization and generation engine built on **DSPy 3.5**, **GEPA**, **SQLite (WAL)**, and a **Human Tone & Dialect Engine (`Register & Dialect Engine`)** via **OpenRouter**. Architecturally decoupled from the UI (`Zero-Streamlit Core`, zero `scikit-learn`), it powers three interfaces from a single core: the **Content Studio (Streamlit) UI**, a **Command-Line Interface (`CLI`)**, and an **`MCP` server over `STDIO`** for IDEs and **Obsidian**.

---

## 🎯 What Makes This Project Different?

Instead of relying on a static prompt that churns out repetitive AI-cliché copy, **DSPy Social Content Optimizer** builds a deterministic content production loop that compounds in quality over time:

1. **Parallel 3-Angle Tournament (`Pairwise 3-Angle Tournament`) + Iterative Refinement (`Hill-Climbing`):** Generates 3 distinct angles in parallel (`dspy.Parallel`), filters them through deterministic gates (`PostValidator`), and ranks them via a low-token `Pairwise Judge`—allowing one-click angle switching or iterative hill-climbing in `DSPy Lab Mode`.
2. **Multi-Workspace Isolation (`Workspaces`) + `Fact Vault`:** Complete isolation per brand or client (active platforms, persona, dialect, rubrics, run history, and voice profile), deterministically injecting verified product facts, pricing, and links while blocking `banned_phrases` inside `PostValidator`.
3. **Learn Your Real Voice (`Dynamic Few-Shot` + `Fixed GEPA` + `Auto-Voice Nudge`):** Captures your actual published manual edits (`human_final_output`) and performance tags (`🔥 High Engagement` / `👎 Weak`), retrieves top winners automatically at `$0` compilation cost by default, and surfaces a quiet nudge once `5+` new winners accumulate to recompile your voice profile.
4. **Zero-Friction Content Ingest:** Paste a URL (SSRF-protected web article, GitHub repository, or YouTube video with transcripts) or upload **Markdown / Obsidian** and **PDF** files to extract verified facts automatically and send them straight to the Studio, Campaign Generator, or `Fact Vault`.
5. **Weekly Multi-Angle Campaign Generator:** Turns a single product sheet or technical note into **3–5 distinct weekly publishing angles** (*Educational, Customer Story/Proof, Comparison, Direct Offer, Build-in-Public*) with ready-to-use **Obsidian Markdown** and **JSON** exports.
6. **Smart Routing & Parallel Repurposing (`Smart Route` + `Cascade`):** Recommends the best-fit platform for your idea, then repurposes the winning post across your other platforms in parallel while respecting each platform's constraints and `Fact Vault`.
7. **Human Tone & Dialect Engine (`Register & Dialect Engine` — Phase 4 & 5 / `v12`–`v13`):** Swappable tone/dialect packs completely separated from code (`Register Packs` in JSON, shipping with **5 built-in packs**: `egyptian_tech_builder`, `egyptian_business_brand`, `white_arabic_tech`, `gulf_tech_business`, and `levantine_creator`, plus custom/personal packs in `data/register_packs/`). Features pure-Python **`TF-IDF Cosine`** retrieval with a `Seed Corpus` to solve cold starts, automatic cross-platform register shifts, an interactive 4-level **`Warmth / Register Dial`**, and a priority-based **`Preferred Glossary`** to preserve English technical terms (`Docker Compose`, `API`, `CI/CD`, `SQLite WAL`, `VPS`...) without awkwardly Arabizing them or over-Englishing everyday words.
8. **Hybrid Anti-Bot & Formal-Drift Gate (`$0`) + Personal Dialect Pack Extractor:** A two-layer deterministic gate inside `PostValidator` that catches robotic phrasing, stiff MSA drift, and repetitive relative-clause patterns (`الذي/التي`) across Arabic dialects (Egyptian, Gulf, and Levantine), backed by a statistical `Character 4-gram` signal (Lidstone smoothing $\gamma=0.1$ for Egyptian at `>= 120` Arabic characters to prevent false positives on short X posts) that emits targeted `Drift Repair` instructions. Paired with **`pack_extractor.py`**, which converts 3–10 of your past posts into a ready-to-use custom `Register Pack` at `$0` cost (or with optional AI enrichment).

---

## 📱 Supported Platforms & Formats

| Platform | ID (`platform_id`) | Max Length | Fold Rule / Notes |
| :--- | :--- | :--- | :--- |
| **X (Twitter) — Single Post** | `x_single` | 280 chars | Counts URLs as 23 chars (`t.co`) |
| **X (Twitter) — Surgical Thread** | `x_thread` | 280 chars / tweet | Surgical rewrite of the weakest tweet in a thread with automatic numbering (`1/N`) |
| **LinkedIn — Post** | `linkedin_post` | 3,000 chars | Fold preview `<= 210` chars before `...see more` |
| **Instagram — Post & Caption** | `instagram_post` | 2,200 chars | Fold preview `<= 125` chars before `...more` |
| **Instagram — Carousel Slides** | `instagram_carousel` | 220 chars / slide | Swipe-worthy cover + focused slides + localized numbering (`شريحة 1/N`) |
| **Facebook — Post** | `facebook_post` | 3,000 chars | Conversational, audience-friendly tone with fold preview `<= 240` chars |

---

## ✨ Key Capabilities & Technical Highlights

* **Two UI Modes:**
  * **Creator Mode (Default):** Calm, distraction-free workspace opening directly onto the editor, visual fold preview, quick copy, direct editing (`Inline Edit & Save`), and surgical steering controls (`Steering Chips`) including verbatim first-line locking (`Lock Hook`).
  * **DSPy Lab Mode:** Full control over generator/judge models, adapters (`XMLAdapter`, `JSONAdapter`, `ChatAdapter`), optimization strategy (`Pairwise` / `Hill-Climbing`), voice strategy (`Dynamic Few-Shot` / `GEPA` / `Hybrid`), weighted rubrics, and USD cost telemetry.
* **Reliable Local Storage (`SQLite WAL` — Schema `v3`):** Single database file `data/post_optimizer.db` (with safe backward-compatible one-time migration and backup of legacy JSON files + full RFC-8259 JSON export) housing 7 relational tables: `workspaces` (including `default_register_pack`), `fact_vault`, `glossary_entries`, `platform_rubrics`, `runs`, `cascade_outputs`, and `voice_profiles`.
* **Register Packs + Warmth Dial + 5 Arabic Dialects + 4 Writing Personas:**
  * **5 Built-in `Register Packs`:** `egyptian_tech_builder` (educated Egyptian tech builder), `egyptian_business_brand` (warm Egyptian business brand), `white_arabic_tech` (pan-Arab educated "white Arabic" for Egypt, Gulf, and Levant audiences), `gulf_tech_business` (professional, warm Gulf tone), and `levantine_creator` (warm, educated Levantine tone), plus automatic **`Personal Dialect Pack` extraction** from 3–10 past posts saved to `data/register_packs/`.
  * **Interactive `Warmth / Register Dial`:** 4 explicit levels across the sidebar, CLI (`--warmth`), and MCP server (`formal_calm` calm modern MSA → `white_arabic` educated white Arabic → `educated_egyptian` professional everyday Egyptian → `warm_brand` warm, approachable colloquial).
  * **`Preferred Glossary`:** Two-tier merge (pack defaults + `Workspace` overrides) supporting English inflections and Arabic prefixes (`وال/فال/بال/لل/و/ف/ب/ل`), conditionally injecting **only the top 5 matches**.
  * **Dialects (5):** `professional_modern` (smooth professional Arabic), `egyptian_colloquial` (natural Egyptian), `gulf_colloquial` (natural Gulf), `levantine_colloquial` (natural Levantine), and `formal_msa` (formal MSA).
  * **Personas (4):** `tech_practitioner`, `business_sales`, `educator_creator`, and `custom`.
* **Layered Headless Engine + `CLI`, `MCP`, and Diagnostics:** Clean layered architecture (`controllers/ + ui/ ──▶ services/ ──▶ core/ + repositories/ + clients/ ──▶ transport/ ──▶ models.py & shared/`) free of `streamlit` and `scikit-learn` in the core, powering the CLI (including `post-optimizer doctor`, `packs extract|delete`, `--warmth`, `--debug-prompt`, and `--show-examples` on `stderr`) and a standard `MCP` server (12 tools and 3 read resources).

---

## 📂 Project Structure

```text
dspy-post-optimizer/
├── .env                              # OpenRouter API key (local, gitignored)
├── .env.example                      # Environment variable template
├── .gitignore
├── PLAN.md                           # Local development plan & deferred backlog (gitignored)
├── pyproject.toml                    # Package config (0.14.0), CLI/MCP entry points, ruff/mypy/pytest
├── README.md                         # Primary documentation (English)
├── README.ar.md                      # Arabic documentation (العربية)
├── uv.lock
│
├── src/
│   └── post_optimizer/
│       ├── __init__.py               # Package version (0.14.0)
│       ├── constants.py              # Constants, AI clichés, warmth presets, platform & path configs
│       ├── models.py                 # Leaf Pydantic models (Workspaces, FactVault, RegisterPack, DriftReport...)
│       ├── platforms.py              # 6 platform rules, 4 personas, 5 dialects, and Warmth Dial
│       ├── lm_factory.py             # Isolated DSPy LM factory without leaking global dspy.settings
│       ├── db.py                     # SQLite (WAL) schema v3 initialization & helpers
│       ├── migrations.py             # Safe one-time migration from legacy JSON files to SQLite
│       ├── config/                   # Composition Root (container.py, env.py, paths.py)
│       ├── shared/                   # Leaf pure helpers (text.py, rubrics.py, settings.py, html_renderers.py)
│       ├── transport/                # Safe HTTP transport (SSRF-hardened) & pure-Python MCP STDIO framing
│       ├── clients/                  # Outbound clients (openrouter_client, github_client, web_article_client, youtube_client)
│       ├── repositories/             # Persistence protocols, FS/pack/voice stores, and sqlite/ repositories
│       ├── services/                 # Headless use-case services (generation, steering, routing, ingest, packs, voice, validation, workspaces, runs, diagnostics)
│       ├── controllers/              # Thin adapters for CLI (cli/parser, commands, formatting) and MCP (mcp/server, schemas)
│       ├── cli.py / mcp_server.py    # Public CLI (`post-optimizer`) and MCP (`post-optimizer-mcp`) entry points
│       ├── service.py / utils.py / storage.py / helpers.py / openrouter.py  # Backward-compatible facades
│       ├── register_packs/           # 5 built-in tone & dialect packs (JSON decoupled from code)
│       │   ├── egyptian_tech_builder.json
│       │   ├── egyptian_business_brand.json
│       │   ├── white_arabic_tech.json
│       │   ├── gulf_tech_business.json
│       │   └── levantine_creator.json
│       ├── core/                     # Pure DSPy engine (zero Streamlit, zero scikit-learn)
│       │   ├── validators.py         # Deterministic PostValidator + Drift Gate + banned_phrases check
│       │   ├── register_packs.py     # Register Pack loader/saver & cross-platform register shifts
│       │   ├── pack_extractor.py     # Hybrid Personal Dialect Pack extractor ($0 or AI) from 3–10 posts
│       │   ├── glossary.py           # Priority Preferred Glossary matcher & code-switching guard
│       │   ├── drift_gate.py         # $0 Hybrid Drift Gate (Egyptian/Gulf/Levantine + Char 4-gram)
│       │   ├── single_generator.py / evaluator.py / repair.py / telemetry.py
│       │   ├── angles.py             # Parallel 3-Angle + Pairwise Tournament Judge
│       │   ├── thread_engine.py      # Thread & carousel planning, building, and surgical editing
│       │   ├── hill_climbing.py      # Iterative hill-climbing for single and multi-part posts
│       │   ├── steerer.py            # Steering Chips + deterministic Lock Hook
│       │   ├── router.py             # Smart Route platform recommender
│       │   ├── cascade.py            # Parallel cross-platform repurposing with register adaptation
│       │   ├── voice_learning.py     # Pure TF-IDF Cosine + Seed Corpus + Auto-Voice Nudge + Holdout A/B
│       │   ├── gepa_trainer.py       # dspy.GEPA voice compiler with train/val split
│       │   ├── ingest_parsers.py / fact_extractor.py / ingest.py
│       │   ├── campaign.py           # Weekly 3–5 angle campaign generator + MD/JSON export
│       │   └── dspy_modules.py / optimizer_contract.py / prompt_formatting.py
│       └── ui/                       # Streamlit UI layer
│           ├── app.py                # Content Studio entrypoint (Register Pack & Warmth Dial)
│           ├── cache.py / theme.py / sidebar.py / runtime_config.py / optimization_manager.py
│           ├── state/                # Typed session state managers (composer, run, workspace)
│           ├── tabs/                 # Studio tabs (composer, ingest, campaign, cascade, vault, packs, voice)
│           └── views/                # UI views (preview, inspector, history, pack_extractor, gepa_trainer, styles...)
│
├── data/                             # Local runtime data (gitignored)
│   ├── post_optimizer.db             # SQLite database (WAL — Schema v3)
│   ├── register_packs/               # User-created Personal Dialect Packs (JSON)
│   ├── backups/                      # Pre-migration backups
│   └── compiled_profiles/            # Isolated GEPA voice profiles per Workspace/Platform
│
└── tests/                            # 270 offline automated tests (Phase 0–7, R1–R6, Waves 1–4, review-report1)
```

---

## ⚙️ Requirements & Setup

### 1. Prerequisites
* **Python** `>= 3.10` and `< 3.15`
* **`uv`** for environment and dependency management
* An **OpenRouter** API key (required for AI generation commands; local commands such as `doctor --no-network`, `packs`, `glossary`, `workspaces`, `facts`, `validate`, `ingest` on local files, and `export` run locally at `$0` without an API key)

### 2. Install Dependencies
```powershell
uv sync --extra dev
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your OpenRouter API key:

```powershell
Copy-Item .env.example .env
```

Then edit `.env`:
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

---

## 🚀 Usage & Testing

### 1. Launch Content Studio (Streamlit UI)
```powershell
uv run streamlit run src/post_optimizer/ui/app.py --server.port 5000
```
Once started, open `http://localhost:5000` in your browser.

### 2. Quick CLI Examples (`post-optimizer`)
The CLI runs directly on top of the decoupled engine without launching Streamlit and supports `--json` for scripting and automation:

```bash
# Show version, help, and check environment readiness (doctor always prints human diagnostics to stderr)
uv run post-optimizer --version
uv run post-optimizer --help
uv run post-optimizer doctor --no-network
uv run post-optimizer doctor --live --json

# List available Register Packs (5 built-in + personal packs) and extract/delete a personal pack
uv run post-optimizer packs list
uv run post-optimizer packs extract --name "My Founder Voice" --file ./my_past_posts.md --platform linkedin_post --bind-workspace
uv run post-optimizer packs delete personal_my_founder_voice

# Create a new workspace bound to a Register Pack and list workspaces
uv run post-optimizer workspaces create "IT Builder Studio" --platforms linkedin_post,x_single --persona tech_practitioner --dialect egyptian_colloquial --pack egyptian_tech_builder
uv run post-optimizer workspaces list

# Manage Preferred Glossary entries and test conditional top-5 matching
uv run post-optimizer glossary add --workspace default --source "uv" --target "uv" --variants "مدير الحزم uv" --kind keep_english --priority 96
uv run post-optimizer glossary list --workspace default --pack egyptian_tech_builder --match "نقلنا المشروع إلى حاويات دوكر باستخدام مدير الحزم uv"

# Add verified facts and banned phrases to Fact Vault
uv run post-optimizer facts add --workspace default --category "Pricing & Offers" --content "Cold brew 95 EGP every Friday" --banned "إطلاق العنان, game-changer"
uv run post-optimizer facts list --workspace default

# Validate a post against platform limits + Fact Vault + Hybrid Drift Gate + AI clichés ($0)
uv run post-optimizer validate --platform linkedin_post --pack egyptian_tech_builder --text "Your post text here" --json

# Ingest an Obsidian note, PDF file, or URL and save extracted facts to Fact Vault
uv run post-optimizer ingest --file ./note.md --save-vault
uv run post-optimizer ingest --url "https://example.com/article" --save-vault --json

# Generate an optimized post with Register Pack + Warmth Dial, printing TF-IDF examples and final prompt to stderr
uv run post-optimizer generate --platform linkedin_post --pack egyptian_tech_builder --warmth white_arabic --text "We moved our stack to a single VPS with Docker Compose and cut costs by 75%." --debug-prompt --show-examples

# Generate a 5-angle weekly campaign and export to Obsidian-ready Markdown
uv run post-optimizer campaign --file ./product_sheet.md --platform linkedin_post --pack gulf_tech_business --warmth educated_egyptian --out ./weekly.md --debug-prompt

# Repurpose an approved post across target platforms in parallel with automatic per-platform register adaptation
uv run post-optimizer cascade --source-platform linkedin_post --targets x_single,facebook_post --pack levantine_creator --warmth warm_brand --text "Your approved post here" --debug-prompt

# Export the entire SQLite database as a single JSON file
uv run post-optimizer export --out ./post_optimizer_backup.json
```

### 3. Configure the MCP Server in an IDE (Cursor / Claude Desktop / VS Code) or Obsidian MCP
The project includes a standard **`MCP`** server over **`STDIO`** (pure-Python JSON-RPC 2.0 automatically supporting both **NDJSON** and **`Content-Length` LSP framing** with zero extra dependencies).

Add the following entry to your MCP client configuration (e.g., `mcp.json` in Cursor, `claude_desktop_config.json` in Claude Desktop, or your Obsidian MCP plugin), replacing the directory path with your local path to the repository:

```json
{
  "mcpServers": {
    "post-optimizer": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/path/to/dspy-post-optimizer",
        "post-optimizer-mcp"
      ]
    }
  }
}
```

*(You can also run the server directly via `uv run post-optimizer-mcp`, `uv run post-optimizer mcp`, or `uv run python -m post_optimizer.mcp_server`.)*

**12 Tools Exposed via MCP (`tools/list`):**
* `list_workspaces` — List all isolated workspaces.
* `list_register_packs` — List available built-in and personal `Register Packs`.
* `extract_personal_pack` — Extract and save a `Personal Dialect Pack` from 3–10 past posts (`$0` or optional AI enrichment), with optional workspace binding.
* `get_fact_vault` — Read verified facts and `banned_phrases` for a workspace.
* `add_fact` — Add a verified fact or banned phrases to `Fact Vault`.
* `get_glossary` — Inspect the merged glossary (`Register Pack` + `Workspace`) or test top-5 conditional matches against sample text.
* `add_glossary_entry` — Add a `Preferred Glossary` rule (`keep_english` / `prefer_arabic` / `brand_term`) with priority and variants.
* `validate_post` — Run `$0` deterministic checks for platform limits, links, `banned_phrases`, Hybrid Drift Gate (`drift_report` via `register_pack_id`), and `AI-Slop`.
* `ingest_content` — Ingest a URL (article/GitHub/YouTube), local file (`.md`/`.txt`/`.pdf`), or raw Obsidian note and extract facts.
* `generate_post` — Generate and optimize a post aligned with platform rules, workspace facts, `Register Pack`, `warmth_level`, and learned voice.
* `generate_campaign` — Generate a 3–5 angle weekly campaign with Markdown/JSON output, supporting `register_pack_id` and `warmth_level`.
* `cascade_repurpose` — Repurpose an approved post across other platforms in parallel with per-platform register adaptation and `warmth_level`.

**Read Resources Exposed via MCP (`resources/list`):**
* `post-optimizer://workspaces`
* `post-optimizer://register-packs`
* `post-optimizer://workspace/{workspace_id}/fact-vault`

### 4. Code Quality Checks & Test Suite
```powershell
uv run ruff check .
uv run mypy src
uv run pytest -v
```
The package currently includes **270 automated tests** that run completely **offline**, covering the core engine, storage (`SQLite v3`), the 5 built-in `Register Packs`, `Personal Dialect Pack` extraction, `Warmth Dial`, `TF-IDF Cosine`, `Preferred Glossary`, Hybrid `Drift Gate`, SSRF protection, campaigns, Streamlit UI (`AppTest`), CLI (`doctor`, `packs extract|delete`, `--warmth`, `--debug-prompt`), MCP server, `Dual-Domain A/B Benchmark`, and the layered architecture & audit hardening regressions (`Phase 6`, `Phase 7`, `R1`–`R6`, `Waves 1–4`, and `review-report1`).

---

## 🗺️ Roadmap Status

See [`PLAN.md`](./PLAN.md) *(local-only, gitignored)* for active tracking and the deferred backlog (`Deferred / Draft Backlog`):
* **Phase 0 – Phase 3 (`v8` – `v11`):** Completed `[x]` — Decoupled core, `Pairwise 3-Angle`, `Creator Mode`, `SQLite WAL`, `Workspaces`, `Fact Vault`, `Voice Learning + GEPA`, `Content Ingest`, `Weekly Campaigns`, `CLI`, and `MCP Server`.
* **Phase 4 (`v12`):** Completed `[x]` — `Register & Dialect Engine`: pluggable `Register Packs`, pure `TF-IDF Cosine` retrieval with `Seed Corpus`, `Preferred Glossary` & `Code-Switching` protection, `$0` `Hybrid Drift Gate`, and diagnostic tools (`doctor`, `--debug-prompt`, `--show-examples`).
* **Phase 5 (`v13`):** Completed `[x]` — Expanded built-in packs to 5 (`white_arabic_tech`, `gulf_tech_business`, `levantine_creator` + Levantine dialect & generalized multi-dialect Drift Gate), 4-level interactive `Warmth / Register Dial`, and `Personal Dialect Pack` extraction from 3–10 past posts.
* **Phase 6 (`v0.13.1`):** Completed `[x]` — Engine hardening and full audit fixes (`Pass 1` & `Pass 2` + audit of all 5 built-in packs): word-boundary checks in dialect extractor, `Drift Gate` for threads and carousels, `language="en"` and `Warmth Dial` consistency, token/cost accounting for repair passes, Arabic normalization in `banned_phrases`, `4-gram` calibration & caching, reduced SQLite writes, SSRF & bounded streaming hardening in `Ingest`, and `CLI`/`MCP`/UI hardening (**193 passing tests**).
* **Phase 7 (`v0.14.0`):** Completed `[x]` — Refactored to a layered architecture (`transport/`, `clients/`, `repositories/`, `config/container.py`, `services/`, `controllers/cli`, `controllers/mcp`, `ui/state`, `ui/views`, `ui/tabs`), strict type checking (`mypy src` with 0 errors), and comprehensive audit hardening (`R1`–`R6`, `Waves 1–4`, `Waves A–C`, and `review-report1`) across SQLite, RFC-8259 JSON export, glossary deduplication, MCP/CLI, and UI (**270 passing tests**).
* **Deferred / Draft:** `Contract` phase to retire legacy compatibility shims (`Phase 8 / v0.15.0`), optional `models.py` split, silent cultural translator during `Ingest` (`Think Global, Speak Local`), extended `4-gram` dialect model training (only if field testing warrants it), and the `SaaS Decision Gate` (after field-testing with 20 real users).
