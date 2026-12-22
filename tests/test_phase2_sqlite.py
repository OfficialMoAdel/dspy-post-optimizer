"""Offline Phase 2.1 verification tests for SQLite (WAL mode), safe one-time migration, backup, and JSON export."""

import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Dict

import pytest
from streamlit.testing.v1 import AppTest

from post_optimizer import utils
from post_optimizer.constants import DATA_DIR, DEFAULT_WORKSPACE_ID
from post_optimizer.db import SCHEMA_VERSION, Database
from post_optimizer.migrations import ensure_migrated, migrate_json_to_sqlite
from post_optimizer.models import (
    CascadeDraft,
    CategoryConfig,
    FactVaultEntry,
    OptimizationRecord,
    VoiceProfileRecord,
    Workspace,
)

APP_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "post_optimizer" / "ui" / "app.py"
)


# =============================================================================
# 1. Zero Streamlit Dependency in db.py & migrations.py
# =============================================================================


def test_db_and_migrations_import_without_streamlit() -> None:
    script = (
        "import sys\n"
        "import post_optimizer.db\n"
        "import post_optimizer.migrations\n"
        "import post_optimizer.utils\n"
        "assert 'streamlit' not in sys.modules, 'streamlit leaked into db/migrations!'\n"
        "print('DB_CLEAN_NO_STREAMLIT')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "DB_CLEAN_NO_STREAMLIT" in proc.stdout


# =============================================================================
# 2. SQLite WAL Mode & Exact Relational Schema Verification
# =============================================================================


def test_sqlite_wal_mode_and_exact_schema_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "post_optimizer.db"
    db = Database(db_path=str(db_path))

    assert db.get_journal_mode() == "wal"

    expected_tables = {
        "workspaces": {
            "id",
            "name",
            "active_platforms_json",
            "default_persona",
            "default_dialect",
            "created_at",
        },
        "fact_vault": {
            "id",
            "workspace_id",
            "category",
            "content",
            "banned_phrases_json",
            "updated_at",
        },
        "platform_rubrics": {
            "workspace_id",
            "platform_id",
            "categories_json",
        },
        "runs": {
            "id",
            "workspace_id",
            "platform_id",
            "input_text",
            "ai_best_output",
            "human_final_output",
            "outcome_tag",
            "tokens_json",
            "cost_usd",
            "models_json",
            "created_at",
        },
        "cascade_outputs": {
            "id",
            "run_id",
            "target_platform_id",
            "content_json",
            "visual_idea",
            "error_text",
        },
        "voice_profiles": {
            "id",
            "workspace_id",
            "platform_id",
            "dialect",
            "strategy",
            "artifact_path",
            "val_metrics_json",
            "trained_on_count",
            "updated_at",
        },
    }

    with sqlite3.connect(str(db_path)) as conn:
        for table, expected_cols in expected_tables.items():
            cols = {
                row[1]
                for row in conn.execute(f"PRAGMA table_info({table});").fetchall()
            }
            assert expected_cols.issubset(cols), (
                f"Table '{table}' missing columns: {expected_cols - cols}"
            )

    # Default workspace auto-provisioned
    workspaces = db.list_workspaces()
    assert len(workspaces) == 1
    assert workspaces[0].id == DEFAULT_WORKSPACE_ID


# =============================================================================
# 3. Full CRUD Across All 6 Tables + Foreign Key Cascade + JSON Export
# =============================================================================


def test_sqlite_crud_cascade_and_portable_json_export(tmp_path: Path) -> None:
    db = Database(db_path=str(tmp_path / "studio.db"))

    # Create a second brand workspace
    ws = db.upsert_workspace(
        Workspace(
            id="brand_coffee",
            name="Roast Lab Cairo",
            active_platforms=["instagram_post", "facebook_post"],
            default_persona="business_brand",
            default_dialect="egyptian_colloquial",
        )
    )
    assert db.get_workspace("brand_coffee") is not None
    assert ws.default_dialect == "egyptian_colloquial"

    # Fact vault with banned phrases
    fact = db.upsert_fact(
        FactVaultEntry(
            workspace_id="brand_coffee",
            category="Offers",
            content="Cold brew 20% off every Friday, order via DM.",
            banned_phrases=["إطلاق العنان", "game-changer"],
        )
    )
    assert fact.id is not None
    facts = db.list_facts("brand_coffee")
    assert len(facts) == 1
    assert facts[0].banned_phrases == ["إطلاق العنان", "game-changer"]

    # Platform rubrics isolated per workspace
    db.save_platform_rubrics(
        {
            "instagram_post": [
                CategoryConfig(
                    name="Local Warmth", description="Authentic Cairo tone", weight=2.0
                )
            ]
        },
        workspace_id="brand_coffee",
    )
    brand_rubrics = db.load_platform_rubrics("brand_coffee")
    default_rubrics = db.load_platform_rubrics(DEFAULT_WORKSPACE_ID)
    assert brand_rubrics["instagram_post"][0].name == "Local Warmth"
    assert default_rubrics["instagram_post"][0].name != "Local Warmth"

    # Run + human feedback + linked cascade outputs
    run_id = db.add_run(
        OptimizationRecord(
            timestamp="2026-12-19 02:00:00",
            mode="single",
            platform_id="instagram_post",
            input_text="Friday cold brew promo",
            best_output="AI drafted cold brew caption",
            best_score=8.7,
            iterations_run=1,
            generator_model="openrouter/test/gen",
            evaluator_model="openrouter/test/eval",
            categories=["Local Warmth"],
            total_tokens=1420,
            cost_usd=0.0042,
        ),
        workspace_id="brand_coffee",
    )
    assert db.update_run_feedback(
        run_id,
        human_final_output="Human polished cold brew caption!",
        outcome_tag="high_engagement",
    )

    db.save_cascade_outputs(
        run_id,
        [
            CascadeDraft(
                platform_id="facebook_post",
                platform_label="Facebook — Post",
                kind="single",
                content="Facebook promo draft",
                visual_suggestion="Iced coffee pour over glass",
            ),
            CascadeDraft(
                platform_id="instagram_carousel",
                platform_label="Instagram — Carousel",
                kind="multi",
                content=["Slide 1 cover", "Slide 2 offer"],
            ),
        ],
    )
    cascades = db.list_cascade_outputs(run_id)
    assert len(cascades) == 2
    assert cascades[1].content == ["Slide 1 cover", "Slide 2 offer"]

    # Voice profile metadata
    vp = db.upsert_voice_profile(
        VoiceProfileRecord(
            workspace_id="brand_coffee",
            platform_id="instagram_post",
            dialect="egyptian_colloquial",
            strategy="gepa",
            artifact_path="data/compiled_profiles/brand_coffee_ig.json",
            val_metrics={"best_val_score": 8.9},
            trained_on_count=6,
        )
    )
    assert vp.id is not None
    assert len(db.list_voice_profiles("brand_coffee", "instagram_post")) == 1

    # Full portable JSON export contains every table cleanly
    exported = json.loads(db.export_all_to_json())
    assert exported["schema_version"] == SCHEMA_VERSION
    assert len(exported["workspaces"]) == 2
    assert len(exported["fact_vault"]) == 1
    assert len(exported["runs"]) == 1
    assert exported["runs"][0]["human_final_output"] == "Human polished cold brew caption!"
    assert exported["runs"][0]["outcome_tag"] == "high_engagement"
    assert len(exported["cascade_outputs"]) == 2
    assert len(exported["voice_profiles"]) == 1

    # Deleting workspace cascades cleanly to facts, runs, cascade_outputs, and voice_profiles
    assert db.delete_workspace("brand_coffee") is True
    assert db.list_facts("brand_coffee") == []
    assert db.list_runs("brand_coffee") == []
    assert db.list_cascade_outputs(run_id) == []
    assert db.list_voice_profiles("brand_coffee") == []


# =============================================================================
# 4. Safe One-Time Migration on Real Project `data/*.json` Copy (Zero Loss + Backup + Idempotency)
# =============================================================================


def test_real_data_json_migration_zero_loss_verified_backup_and_idempotent(
    tmp_path: Path,
) -> None:
    staging_data = tmp_path / "data"
    staging_data.mkdir()

    # Copy all real project JSON files + compiled_profiles into isolated staging dir
    real_data = Path(DATA_DIR)
    copied_json_names = []
    for json_file in real_data.glob("*.json"):
        shutil.copy2(json_file, staging_data / json_file.name)
        copied_json_names.append(json_file.name)

    real_profiles = real_data / "compiled_profiles"
    if real_profiles.is_dir():
        shutil.copytree(real_profiles, staging_data / "compiled_profiles")

    expected_runs = (
        json.loads(
            (staging_data / "optimization_history.json").read_text(encoding="utf-8")
        )
        if (staging_data / "optimization_history.json").is_file()
        else []
    )
    expected_inputs = (
        json.loads((staging_data / "input_history.json").read_text(encoding="utf-8"))
        if (staging_data / "input_history.json").is_file()
        else []
    )

    db_path = staging_data / "post_optimizer.db"
    report1 = migrate_json_to_sqlite(db_path=str(db_path), data_dir=staging_data)

    assert report1.migrated is True
    assert report1.already_migrated is False
    assert report1.runs_count == len(expected_runs)
    assert report1.input_history_count == len(expected_inputs)

    # Verified pre-migration backup must exist and match original file sizes
    assert report1.backup_dir is not None
    backup_path = Path(report1.backup_dir)
    assert backup_path.is_dir()
    for fname in copied_json_names:
        assert (backup_path / fname).is_file()
        assert (backup_path / fname).stat().st_size == (
            staging_data / fname
        ).stat().st_size

    # Verify zero loss & exact content fidelity (single strings AND multi-part threads)
    db = Database(db_path=str(db_path))
    migrated_runs = db.list_runs(DEFAULT_WORKSPACE_ID)
    assert len(migrated_runs) == len(expected_runs)
    for orig, got in zip(expected_runs, migrated_runs):
        assert got.input_text == orig["input_text"]
        assert got.best_output == orig["best_output"]
        assert got.best_score == pytest.approx(orig["best_score"])
        assert got.timestamp == orig["timestamp"]

    assert db.load_input_history(DEFAULT_WORKSPACE_ID) == expected_inputs

    if (staging_data / "compiled_profiles" / "x_single_voice.json").is_file():
        assert report1.voice_profiles_count >= 1
        vps = db.list_voice_profiles(DEFAULT_WORKSPACE_ID, "x_single")
        assert len(vps) == 1
        assert vps[0].trained_on_count == 3

    # Running migration a second time MUST be a strict no-op (no duplicate rows)
    report2 = ensure_migrated(db_path=str(db_path), data_dir=staging_data)
    assert report2.migrated is False
    assert report2.already_migrated is True
    assert len(db.list_runs(DEFAULT_WORKSPACE_ID)) == len(expected_runs)


# =============================================================================
# 5. Streamlit AppTest: Auto-Migration & Export JSON Button in UI
# =============================================================================


def _mock_catalog(free_only: bool = False) -> Dict[str, str]:
    return {"🆓 Stub Free Model [stub/free:free]": "openrouter/stub/free:free"}


def test_apptest_sqlite_migration_and_export_json_button(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        json.dumps(
            {
                "selected_model": "openrouter/stub/free:free",
                "evaluator_model": "openrouter/stub/free:free",
                "adapter": "xml",
                "platform_id": "x_single",
                "active_platforms": ["x_single", "linkedin_post"],
                "free_models_only": True,
                "studio_mode": "lab",
            }
        ),
        encoding="utf-8",
    )
    opt_hist = tmp_path / "optimization_history.json"
    opt_hist.write_text(
        json.dumps(
            [
                OptimizationRecord(
                    timestamp="2026-12-18 12:00:00",
                    mode="single",
                    platform_id="x_single",
                    input_text="SQLite WAL test idea",
                    best_output="SQLite WAL post output",
                    best_score=8.9,
                    iterations_run=1,
                    generator_model="openrouter/stub/free:free",
                    evaluator_model="openrouter/stub/free:free",
                    categories=["Clarity"],
                    total_tokens=900,
                ).model_dump()
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(utils, "SETTINGS_FILE", str(settings_file))
    monkeypatch.setattr(utils, "OPTIMIZATION_HISTORY_FILE", str(opt_hist))
    monkeypatch.setattr(
        utils, "PLATFORM_CATEGORIES_FILE", str(tmp_path / "platform_categories.json")
    )
    monkeypatch.setattr(utils, "HISTORY_FILE", str(tmp_path / "input_history.json"))
    monkeypatch.setattr("post_optimizer.ui.app.fetch_openrouter_models", _mock_catalog)
    monkeypatch.setattr(
        "post_optimizer.ui.app.cached_openrouter_catalog",
        lambda free_only=False: (_mock_catalog(free_only), {}),
    )
    monkeypatch.setattr("post_optimizer.ui.app.initialize_dspy", lambda *a, **kw: True)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # SQLite DB was auto-created & migrated with backup folder
    db_path = tmp_path / "post_optimizer.db"
    assert db_path.is_file()
    assert list((tmp_path / "backups").glob("pre_sqlite_migration_*"))
    assert len(at.session_state["optimization_history"]) == 1
    assert at.session_state["optimization_history"][0].input_text == "SQLite WAL test idea"

    # Export JSON payload works cleanly
    exported = json.loads(utils.export_database_json())
    assert len(exported["runs"]) == 1
    assert exported["runs"][0]["best_output"] == "SQLite WAL post output"
