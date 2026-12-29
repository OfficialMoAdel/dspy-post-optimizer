"""Smoke tests verifying src-layout imports, data/ path resolution, and platform rules."""

import os
from pathlib import Path

from post_optimizer.constants import (
    COMPILED_PROFILES_DIR,
    DATA_DIR,
    PROJECT_ROOT,
    SETTINGS_FILE,
)
from post_optimizer.core.dspy_modules import (
    CascadeRepurposerModule,
    ContentRouterModule,
    TweetGeneratorModule,
)
from post_optimizer.core.gepa_trainer import get_profile_info
from post_optimizer.helpers import is_rtl_text
from post_optimizer.platforms import PLATFORM_PROFILES, get_platform_profile


def test_paths_resolve_into_data_dir() -> None:
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    if not os.environ.get("POST_OPTIMIZER_DATA_DIR"):
        assert DATA_DIR == PROJECT_ROOT / "data"
    assert Path(SETTINGS_FILE).parent == DATA_DIR
    assert Path(COMPILED_PROFILES_DIR).parent == DATA_DIR


def test_platforms_and_helpers() -> None:
    assert len(PLATFORM_PROFILES) == 6
    assert get_platform_profile("linkedin_post").hook_fold_chars == 210
    assert get_platform_profile("instagram_post").hook_fold_chars == 125
    assert is_rtl_text("اختبار محتوى عربي لمنصات التواصل") is True
    assert is_rtl_text("One VPS + Docker Compose") is False


def test_core_modules_instantiate() -> None:
    assert ContentRouterModule() is not None
    assert CascadeRepurposerModule() is not None
    assert TweetGeneratorModule() is not None
    info = get_profile_info("x_single")
    assert Path(info.path).parent == Path(COMPILED_PROFILES_DIR)
