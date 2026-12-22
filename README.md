# DSPy Social Content Optimizer (`dspy-post-optimizer` v0.12.0)

محرك متكامل لتحسين وتوليد محتوى منصات التواصل الاجتماعي بالاعتماد على **DSPy 3.5** و**GEPA** و**SQLite (WAL)** و**محرك النبرة واللهجة البشرية (`Register & Dialect Engine`)** عبر **OpenRouter**، معمارياً مفصول بالكامل عن الواجهة (`Zero-Streamlit Core` وبدون `scikit-learn`) ويوفّر ثلاث طرق للاستخدام فوق نفس المحرك: **واجهة Content Studio (Streamlit)**، و**واجهة سطر أوامر (`CLI`)**، و**خادم `MCP` عبر `STDIO`** لبيئات التطوير و**Obsidian**.

---

## 🎯 ما الذي يميّز المشروع؟

بدلاً من الاعتماد على Prompt ثابت ينتج نصوصاً مكررة مليئة بكليشيهات الذكاء الاصطناعي، يبني **DSPy Social Content Optimizer** دورة إنتاج محتوى حتمية تتراكم قيمتها مع الاستخدام:

1. **بطولة الزوايا المتوازية (`Pairwise 3-Angle Tournament`) + التحسين التكراري (`Hill-Climbing`):** توليد 3 زوايا متمايزة بالتوازي (`dspy.Parallel`)، تصفيتها عبر بوابة حتمية (`PostValidator`)، ثم تحكيمها ثنائياً (`Pairwise Judge`) بأقل استهلاك للتوكنز، مع إتاحة التبديل بين الزوايا بضغطة زر أو تشغيل حلقة التحسين التكراري في `DSPy Lab Mode`.
2. **مساحات عمل متعددة (`Workspaces`) + خزنة الحقائق (`Fact Vault`):** عزل تام لكل علامة تجارية أو عميل (المنصات النشطة، الشخصية، اللهجة، المعايير، السجل، وملف الصوت) مع حقن حقائق المنتج والأسعار والروابط حتمياً ومنع الكلمات الممنوعة (`banned_phrases`) داخل `PostValidator`.
3. **تعلّم صوتك الحقيقي (`Dynamic Few-Shot` + `Fixed GEPA` + `Auto-Voice Nudge`):** التقاط تعديلاتك اليدوية المنشورة فعلياً (`human_final_output`) ووسوم الأداء (`🔥 High Engagement` / `👎 Weak`)، استرجاع أفضل الفائزين تلقائياً بتكلفة تجميع `$0` كخيار افتراضي، وإشعار هادئ عند تراكم `5+` فائزين جدد لتحديث ملف الصوت.
4. **استيراد محتوى بدون احتكاك (`Zero-Friction Content Ingest`):** لصق رابط (مقال ويب مع حماية SSRF / مستودع GitHub / رابط YouTube مع التفريغ النصي) أو رفع ملفات **Markdown / Obsidian** و**PDF** لاستخلاص الحقائق تلقائياً وإرسالها إلى الاستوديو أو الحملة أو `Fact Vault`.
5. **مولّد الحملات الأسبوعية (`Multi-Angle Campaign Generator`):** تحويل ورقة منتج أو ملاحظة تقنية واحدة إلى **3–5 زوايا نشر أسبوعية متميزة** (*تعليمي، قصة عميل/إثبات، مقارنة، عرض مباشر، كواليس البناء*) مع تصدير جاهز لـ **Obsidian Markdown** و**JSON**.
6. **توجيه ذكي وإعادة تدوير متوازي (`Smart Route` + `Cascade`):** اقتراح المنصة الأنسب لفكرتك ثم إعادة صياغة المنشور الفائز لبقية منصاتك بالتوازي مع الالتزام بقيود كل منصة و`Fact Vault`.
7. **محرك النبرة واللهجة البشرية (`Register & Dialect Engine` — Phase 4 / `v12`):** حزم لهجات ونبرات قابلة للتبديل منفصلة تماماً عن الكود (`Register Packs` بصيغة JSON، وتأتي مدمجة بحزمتي `egyptian_tech_builder` للمؤسسين والمبرمجين و`egyptian_business_brand` للمتاجر والبراندات مع إمكانية إضافة حزم مخصصة في `data/register_packs/`)، تدعم استرجاع **`TF-IDF Cosine`** الخالص مع `Seed Corpus` لكسر البداية الباردة، وفروق نبرة تلقائية بين المنصات (`LinkedIn` أرزن مقابل `X` أسرع، و`Facebook` حواري مقابل `Instagram` بصري)، ومعجم تفضيلات **`Preferred Glossary`** بالأولوية لحماية المصطلحات التقنية بالإنجليزية (`Docker Compose`, `API`, `CI/CD`, `SQLite WAL`, `VPS`...) ومنع تغريب الكلمات العادية.
8. **رادار الانزلاق الهجين (`Hybrid Anti-Bot & Formal-Drift Gate` — تكلفة `$0`) والمميّز البصري الموسّع:** بوابة حتمية من طبقتين داخل `PostValidator` تصطاد تراكيب البوتات وانزلاق الفصحى الجامدة وتكرار `الذي/التي` مع إشارة إحصائية مساندة (`Character 4-gram` بتمليس Lidstone $\gamma=0.1$ تُفعَّل فقط عند `>= 120` حرفاً عربياً لمنع الإنذارات الكاذبة على تغريدات X القصيرة) وتولّد توجيه إصلاح جراحي (`Drift Repair`)، مع تمييز بصري ملوّن داخل المعاينة لقوالب البوتات وكليشيهات AI وانزلاق الفصحى والمبالغات.

---

## 📱 المنصات والصيغ المدعومة

| المنصة | المعرّف (`platform_id`) | الحد الأقصى | قاعدة خط القطع / الملاحظات |
| :--- | :--- | :--- | :--- |
| **X (Twitter) — Single Post** | `x_single` | 280 حرفاً | حساب الروابط كـ 23 حرفاً (`t.co`) |
| **X (Twitter) — Surgical Thread** | `x_thread` | 280 حرفاً / تغريدة | تعديل جراحي للتغريدة الأضعف داخل الثريد مع ترقيم تلقائي (`1/N`) |
| **LinkedIn — Post** | `linkedin_post` | 3,000 حرف | معاينة خط القطع `<= 210` أحرف قبل `...see more` |
| **Instagram — Post & Caption** | `instagram_post` | 2,200 حرف | معاينة خط القطع `<= 125` حرفاً قبل `...more` |
| **Instagram — Carousel Slides** | `instagram_carousel` | 220 حرفاً / شريحة | غلاف جاذب للسحب + شرائح مركزة + ترقيم معرّب (`شريحة 1/N`) |
| **Facebook — Post** | `facebook_post` | 3,000 حرف | نبرة حوارية قريبة من الجمهور مع خط قطع `<= 240` حرفاً |

---

## ✨ أبرز القدرات والمزايا التقنية

* **وضعان للواجهة:**
  * **Creator Mode (الافتراضي):** واجهة هادئة تفتح مباشرة على المحرر، المعاينة مع خط القطع البصري، النسخ السريع، التحرير المباشر (`Inline Edit & Save`)، وأزرار التوجيه الجراحي (`Steering Chips`) بما فيها تثبيت السطر الأول حرفياً (`Lock Hook`).
  * **DSPy Lab Mode:** تحكم كامل في النماذج (المولّد والمحكّم)، المحوّلات (`XMLAdapter`, `JSONAdapter`, `ChatAdapter`)، استراتيجية التحسين (`Pairwise` / `Hill-Climbing`)، استراتيجية الصوت (`Dynamic Few-Shot` / `GEPA` / `Hybrid`)، المعايير الموزونة، ومؤشرات التكلفة بالدولار.
* **تخزين محلي موثوق (`SQLite WAL` — Schema `v3`):** ملف واحد `data/post_optimizer.db` (مع ترحيل تلقائي آمن متوافق للخلف ونسخ احتياطي لملفات JSON القديمة + زر تصدير JSON كامل) يضم 7 جداول علائقية: `workspaces` (شاملاً `default_register_pack`), `fact_vault`, `glossary_entries`, `platform_rubrics`, `runs`, `cascade_outputs`, `voice_profiles`.
* **حزم النبرة واللهجة (`Register Packs`) + 4 لهجات عربية + 4 شخصيات كتابة:**
  * **حزم مدمجة (`Register Packs`):** `egyptian_tech_builder` (عامية مصرية مثقفة للـ IT والمؤسسين تحفظ المصطلحات التقنية بالإنجليزية وتفرّق بين LinkedIn وX)، و`egyptian_business_brand` (عامية مصرية دافئة للمتاجر والبراندات على Facebook وInstagram)، مع دعم كامل لحزم JSON مخصصة في `data/register_packs/`.
  * **معجم المصطلحات المفضّلة (`Preferred Glossary`):** دمج مستويين (افتراضيات الحزمة + تخصيصات الـ `Workspace`) مع مطابقة للتصريفات الإنجليزية والسوابق العربية (`وال/فال/بال/لل/و/ف/ب/ل`) وحقن **أعلى 5 مطابقات فقط شرطياً**.
  * **اللهجات:** `professional_modern` (عربية مهنية سلسة)، `egyptian_colloquial` (عامية مصرية طبيعية)، `gulf_colloquial` (خليجية طبيعية)، و`formal_msa` (فصحى رسمية).
  * **الشخصيات:** `tech_practitioner`، `business_sales`، `educator_creator`، و`custom`.
* **محرك منفصل بالكامل + واجهتا `CLI` و`MCP` وأدوات التشخيص:** طبقة خدمة نقية (`service.py`) خالية من `streamlit` و`scikit-learn` تخدم سطر الأوامر (شاملاً `post-optimizer doctor` وخيارَي `--debug-prompt` و`--show-examples` على `stderr`) وخادم `MCP` القياسي (11 أداة وموردان).

---

## 📂 هيكل المشروع

```text
dspy-post-optimizer/
├── .env                          # مفتاح OpenRouter (محلي وغير مرفوع لـ Git)
├── .env.example                  # قالب متغيرات البيئة
├── .gitignore
├── PLAN.md                       # خطة التطوير (Phase 4 مكتملة + قائمة الأفكار المؤجلة)
├── pyproject.toml                # إعدادات الحزمة (0.12.0)، نقاط دخول CLI/MCP، ruff و pytest
├── README.md
├── uv.lock
│
├── src/
│   └── post_optimizer/
│       ├── __init__.py           # الإصدار الحالي (0.12.0)
│       ├── constants.py          # الثوابت، الكليشيهات، وإعدادات المنصات والمسارات
│       ├── models.py             # نماذج Pydantic (Workspaces, FactVault, RegisterPack, Glossary, DriftReport...)
│       ├── platforms.py          # قواعد المنصات الـ 6، الشخصيات، واللهجات، والقواعد الشرطية
│       ├── helpers.py            # RTL، حساب الأطوال، مميّز AI-Slop/Drift، وحقن Fact Vault
│       ├── openrouter.py         # سحب قائمة النماذج وتسعير USD من OpenRouter
│       ├── lm_factory.py         # مصنع نماذج DSPy معزول بدون تسريب dspy.settings
│       ├── db.py                 # طبقة SQLite (WAL) مخطط v3 (شاملة glossary_entries وdefault_register_pack)
│       ├── migrations.py         # ترحيل تلقائي آمن لمرة واحدة من JSON إلى SQLite
│       ├── storage.py            # أدوات الكتابة الذرية والتوافق مع JSON
│       ├── utils.py              # واجهة الوصول الموحدة للتخزين والـ Fact Vault والـ Glossary
│       ├── service.py            # طبقة الخدمة المنفصلة (Headless) + doctor + debug_context
│       ├── cli.py                # واجهة سطر الأوامر (`post-optimizer` مع `doctor` و`packs` و`glossary`)
│       ├── mcp_server.py         # خادم MCP عبر STDIO (`post-optimizer-mcp` — 11 أداة)
│       ├── register_packs/       # حزم النبرة واللهجة المدمجة (JSON منفصلة عن الكود)
│       │   ├── egyptian_tech_builder.json
│       │   └── egyptian_business_brand.json
│       ├── core/                 # محرك DSPy الخالص (صفر Streamlit وصفر scikit-learn)
│       │   ├── validators.py     # PostValidator الحتمي + Drift Gate + منع banned_phrases
│       │   ├── register_packs.py # محمّل Register Packs وفروق نبرة المنصات
│       │   ├── glossary.py       # محرّك مطابقة Preferred Glossary بالأولوية وحماية Code-Switching
│       │   ├── drift_gate.py     # رادار الانزلاق الهجين ($0: Anti-Bot + Formal-Drift + Char 4-gram)
│       │   ├── single_generator.py
│       │   ├── evaluator.py
│       │   ├── angles.py         # Parallel 3-Angle + Pairwise Tournament Judge
│       │   ├── thread_engine.py  # تخطيط وبناء وتعديل الثريد والكاروسيل
│       │   ├── hill_climbing.py  # التحسين التكراري للمنشور الفردي ومتعدد الأجزاء
│       │   ├── steerer.py        # Steering Chips + Lock Hook الحتمي
│       │   ├── router.py         # Smart Route لاقتراح المنصة الأنسب
│       │   ├── cascade.py        # إعادة التدوير المتوازي مع تكييف النبرة حسب المنصة
│       │   ├── voice_learning.py # TF-IDF Cosine الخالص + Seed Corpus + Auto-Voice Nudge + Holdout A/B
│       │   ├── gepa_trainer.py   # مُجمّع الصوت عبر dspy.GEPA مع فصل train/val
│       │   ├── ingest.py         # استيراد URL (SSRF-safe) وGitHub وYouTube وObsidian وPDF
│       │   ├── campaign.py       # مولّد الحملات الأسبوعية (3–5 زوايا) + تصدير MD/JSON
│       │   └── dspy_modules.py   # واجهة تجميعية متوافقة للوحدات الأساسية
│       └── ui/                   # طبقة واجهة Streamlit
│           ├── app.py            # نقطة تشغيل Content Studio الرئيسية (مع اختيار Register Pack)
│           ├── cache.py          # تخزين مؤقت لـ OpenRouter والملفات والنماذج
│           ├── ui_components.py  # المعاينة، مميّز Drift، Fact Vault + Glossary، Ingest، والحملات
│           ├── session_state_manager.py
│           └── optimization_manager.py
│
├── data/                         # البيانات المحلية (مُستثناة من Git)
│   ├── post_optimizer.db         # قاعدة بيانات SQLite (WAL — Schema v3)
│   ├── register_packs/           # حزم Register Packs مخصصة اختيارية للمستخدم (JSON)
│   ├── backups/                  # نسخ احتياطية قبل الترحيل
│   └── compiled_profiles/        # ملفات صوت GEPA المعزولة لكل Workspace/Platform
│
└── tests/                        # 167 اختباراً آلياً بدون إنترنت (Offline)
    ├── test_structure.py
    ├── test_phase0_core.py
    ├── test_phase0_ui_and_storage.py
    ├── test_phase1.py
    ├── test_phase2_sqlite.py
    ├── test_phase2_workspaces_facts.py
    ├── test_phase2_voice_learning.py
    ├── test_phase3_ingest.py
    ├── test_phase3_campaign.py
    ├── test_phase3_cli_mcp.py
    └── test_phase4_register_engine.py
```

---

## ⚙️ المتطلبات والإعداد

### 1. المتطلبات الأساسية
* **Python** `>= 3.10` و `< 3.15`
* أداة **`uv`** لإدارة البيئة والاعتماديات
* مفتاح API من **OpenRouter** (مطلوب لأوامر التوليد بالذكاء الاصطناعي؛ بينما تعمل أوامر `doctor --no-network` و`packs` و`glossary` و`workspaces` و`facts` و`validate` و`ingest` و`export` محلياً مجاناً بدون API)

### 2. تثبيت الاعتماديات
```powershell
uv sync --extra dev
```

### 3. إعداد متغيرات البيئة
انسخ ملف `.env.example` إلى `.env` وأضف مفتاح OpenRouter الخاص بك:

```powershell
Copy-Item .env.example .env
```

ثم عدّل ملف `.env`:
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

---

## 🚀 التشغيل والاختبار

### 1. تشغيل واجهة Content Studio (Streamlit)
```powershell
uv run streamlit run src/post_optimizer/ui/app.py --server.port 5000
```
بعد التشغيل، افتح المتصفح على العنوان المحلي: `localhost:5000`.

### 2. أمثلة تشغيل سريعة (CLI — `post-optimizer`)
تعمل الواجهة الطرفية مباشرةً فوق المحرك المنفصل بدون تشغيل Streamlit وتدعم `--json` للدمج في السكربتات:

```bash
# عرض الإصدار والمساعدة وفحص جاهزية البيئة (doctor يطبع التشخيص البشري على stderr دائماً)
uv run post-optimizer --version
uv run post-optimizer --help
uv run post-optimizer doctor --no-network
uv run post-optimizer doctor --live --json

# استعراض حزم النبرة واللهجة المتاحة (Register Packs)
uv run post-optimizer packs list

# إنشاء مساحة عمل جديدة مرتبطة بـ Register Pack وعرض مساحات العمل
uv run post-optimizer workspaces create "IT Builder Studio" --platforms linkedin_post,x_single --persona tech_practitioner --dialect egyptian_colloquial --pack egyptian_tech_builder
uv run post-optimizer workspaces list

# إدارة معجم المصطلحات المفضّلة (Preferred Glossary) واختبار المطابقة الشرطية (أعلى 5)
uv run post-optimizer glossary add --workspace default --source "uv" --target "uv" --variants "مدير الحزم uv" --kind keep_english --priority 96
uv run post-optimizer glossary list --workspace default --pack egyptian_tech_builder --match "نقلنا المشروع إلى حاويات دوكر باستخدام مدير الحزم uv"

# إضافة حقائق وكلمات ممنوعة إلى Fact Vault
uv run post-optimizer facts add --workspace default --category "Pricing & Offers" --content "Cold brew 95 EGP every Friday" --banned "إطلاق العنان, game-changer"
uv run post-optimizer facts list --workspace default

# التحقق من منشور ضد قيود المنصة + Fact Vault + رادار الانزلاق الهجين (Drift Gate) + كليشيهات AI ($0)
uv run post-optimizer validate --platform linkedin_post --pack egyptian_tech_builder --text "نص المنشور هنا" --json

# استيراد ملاحظة Obsidian أو ملف PDF أو رابط وحفظ الحقائق في Fact Vault
uv run post-optimizer ingest --file ./note.md --save-vault
uv run post-optimizer ingest --url "https://example.com/article" --save-vault --json

# توليد منشور محسّن مع Register Pack وطباعة أمثلة TF-IDF والـ Prompt النهائي على stderr
uv run post-optimizer generate --platform linkedin_post --pack egyptian_tech_builder --text "نقلنا البنية إلى VPS واحد مع Docker Compose ووفرنا 75%." --debug-prompt --show-examples

# توليد حملة أسبوعية من 5 زوايا وتصديرها إلى ملف Markdown جاهز لـ Obsidian
uv run post-optimizer campaign --file ./product_sheet.md --platform linkedin_post --pack egyptian_tech_builder --out ./weekly.md --debug-prompt

# إعادة تدوير منشور معتمد لبقية المنصات بالتوازي مع تكييف النبرة تلقائياً لكل منصة
uv run post-optimizer cascade --source-platform linkedin_post --targets x_single,facebook_post --pack egyptian_tech_builder --text "نص المنشور المعتمد هنا" --debug-prompt

# تصدير قاعدة بيانات SQLite بالكامل كملف JSON
uv run post-optimizer export --out ./post_optimizer_backup.json
```

### 3. إعداد خادم MCP في IDE (مثل Cursor / Claude Desktop / VS Code) أو Obsidian MCP
يوفّر المشروع خادم **`MCP`** قياسياً عبر **`STDIO`** (بروتوكول JSON-RPC 2.0 بـ Python خالص يدعم تلقائياً صيغتي **NDJSON** و**`Content-Length` LSP framing** بدون أي مكتبات إضافية).

أضف الإعداد التالي إلى ملف إعدادات MCP في بيئة التطوير (مثل `mcp.json` في Cursor أو `claude_desktop_config.json` في Claude Desktop أو إضافة MCP في Obsidian)، مع استبدال المسار بمسار المشروع على جهازك:

```json
{
  "mcpServers": {
    "post-optimizer": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "D:/project/dspy/dspy-post-optimizer",
        "post-optimizer-mcp"
      ]
    }
  }
}
```

*(يمكن أيضاً تشغيل الخادم مباشرةً بالأمر `uv run post-optimizer-mcp` أو `uv run post-optimizer mcp` أو `uv run python -m post_optimizer.mcp_server`.)*

**الأدوات الـ 11 المكشوفة عبر MCP (`tools/list`):**
* `list_workspaces` — استعراض جميع مساحات العمل المعزولة.
* `list_register_packs` — استعراض حزم النبرة واللهجة المتاحة (`Register Packs`).
* `get_fact_vault` — قراءة الحقائق الموثّقة والكلمات الممنوعة لمساحة عمل.
* `add_fact` — إضافة حقيقة موثّقة أو كلمات ممنوعة إلى `Fact Vault`.
* `get_glossary` — استعراض معجم المصطلحات المدمج (`Register Pack` + `Workspace`) أو اختبار أعلى 5 مطابقات لنص محدد.
* `add_glossary_entry` — إضافة قاعدة مصطلح مفضّل (`keep_english` / `prefer_arabic` / `brand_term`) بأولوية ومتغيرات.
* `validate_post` — فحص حتمي لقيود المنصة والروابط و`banned_phrases` ورادار الانزلاق الهجين (`drift_report` عبر `register_pack_id`) و`AI-Slop` بتكلفة `$0`.
* `ingest_content` — استيراد رابط (مقال/GitHub/YouTube) أو ملف محلي (`.md`/`.txt`/`.pdf`) أو نص Obsidian مباشر واستخلاص الحقائق.
* `generate_post` — توليد وتحسين منشور متوافق مع المنصة وحقائق مساحة العمل والـ `Register Pack` وصوتها.
* `generate_campaign` — توليد حملة أسبوعية من 3–5 زوايا متميزة مع مخرج Markdown/JSON ودعم `register_pack_id`.
* `cascade_repurpose` — إعادة تدوير منشور معتمد لبقية المنصات بالتوازي مع تكييف نبرة المنصة.

**موارد القراءة المكشوفة عبر MCP (`resources/list`):**
* `post-optimizer://workspaces`
* `post-optimizer://register-packs`
* `post-optimizer://workspace/{workspace_id}/fact-vault`

### 4. فحص جودة الكود وتشغيل الاختبارات
```powershell
uv run ruff check .
uv run pytest -v
```
تضم الحزمة حالياً **167 اختباراً آلياً** تعمل بالكامل بدون اتصال إنترنت (`Offline`) وتغطي المحرك، التخزين (`SQLite v3`)، حزم `Register Packs`، `TF-IDF Cosine`، `Preferred Glossary`، رادار الانزلاق الهجين (`Drift Gate`)، SSRF، الحملات، الواجهة (`AppTest`)، الـ CLI (`doctor` و`--debug-prompt`)، خادم MCP، وتقييم المقارنة المزدوج (`Dual-Domain A/B Benchmark`).

---

## 🗺️ حالة خارطة الطريق

راجع ملف [`PLAN.md`](./PLAN.md) لمتابعة التفاصيل وقائمة الأفكار المؤجلة (`Deferred / Draft Backlog`):
* **Phase 0 – Phase 3 (`v8` – `v11`):** مكتملة `[x]` — المحرك المنفصل، `Pairwise 3-Angle`، `Creator Mode`، `SQLite WAL`، `Workspaces`، `Fact Vault`، `Voice Learning + GEPA`، `Content Ingest`، `Weekly Campaigns`، `CLI`، و`MCP Server`.
* **Phase 4 (`v12`):** مكتملة `[x]` — محرك النبرة واللهجة البشرية (`Register & Dialect Engine`): `Pluggable Register Packs` (`egyptian_tech_builder` + `egyptian_business_brand`)، استرجاع `TF-IDF Cosine` الخالص مع `Seed Corpus`، `Preferred Glossary` وحماية `Code-Switching`، رادار الانزلاق الهجين (`Hybrid Drift Gate` بتكلفة `$0`)، أدوات التشخيص (`doctor` و`--debug-prompt` / `--show-examples`)، و167 اختباراً ناجحاً.
* **المؤجل (`Deferred / Draft`):** استخراج البصمة اللهجوية الشخصية، حزم إضافية (`white_arabic_tech`، خليجي، شامي)، مقياس الدفء التفاعلي، المترجم الثقافي داخل `Ingest`، وبوابة قرار التوزيع (`SaaS Decision Gate` بعد الاختبار مع 20 مستخدماً فعلياً).
