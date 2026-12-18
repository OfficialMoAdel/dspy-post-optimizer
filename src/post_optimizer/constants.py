"""
Central configuration and constants for DSPy Social Content Optimizer v8 (DSPy 3.5).
Supports X (Single & Thread), LinkedIn, Instagram (Post & Carousel), and Facebook.
"""

from pathlib import Path
from typing import Dict, List

# Tweet & Multi-Part Configuration
TWEET_MAX_LENGTH = 280
TWITTER_URL_LENGTH = 23  # X counts every URL as 23 characters via t.co
DEFAULT_THREAD_LENGTH = 5
MIN_THREAD_LENGTH = 2
MAX_THREAD_LENGTH = 10
THREAD_NUMBERING_RESERVE = 7  # Reserves room for "\n\n10/10"

# Score Configuration
MIN_SCORE = 1
MAX_SCORE = 9
DEFAULT_SCORE = 5

# Project & Data Directory Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
DATA_DIR = PROJECT_ROOT / "data"

CATEGORIES_FILE = str(DATA_DIR / "categories.json")
THREAD_CATEGORIES_FILE = str(DATA_DIR / "thread_categories.json")
PLATFORM_CATEGORIES_FILE = str(DATA_DIR / "platform_categories.json")
SETTINGS_FILE = str(DATA_DIR / "settings.json")
HISTORY_FILE = str(DATA_DIR / "input_history.json")
OPTIMIZATION_HISTORY_FILE = str(DATA_DIR / "optimization_history.json")
COMPILED_PROFILES_DIR = str(DATA_DIR / "compiled_profiles")

# Backwards-compatible profile filenames per platform_id
PROFILE_FILENAMES: Dict[str, str] = {
    "x_single": "x_single_voice.json",
    "x_thread": "x_thread_voice.json",
    "linkedin_post": "linkedin_post_voice.json",
    "instagram_post": "instagram_post_voice.json",
    "instagram_carousel": "instagram_carousel_voice.json",
    "facebook_post": "facebook_post_voice.json",
    # Legacy aliases from v7
    "single": "x_single_voice.json",
    "thread": "x_thread_voice.json",
}

# Default Active Platforms & Persona
DEFAULT_PLATFORM_ID = "x_single"
DEFAULT_ACTIVE_PLATFORMS: List[str] = [
    "x_single",
    "x_thread",
    "linkedin_post",
    "instagram_post",
    "instagram_carousel",
    "facebook_post",
]
DEFAULT_PERSONA_ID = "tech_practitioner"
DEFAULT_LANGUAGE = "auto"

LANGUAGE_OPTIONS: Dict[str, str] = {
    "🌐 Auto (Match Input Language)": "auto",
    "🇬🇧 English": "en",
    "🇪🇬 Arabic (العربية)": "ar",
}

# History Configuration
MAX_HISTORY_ITEMS = 50
MAX_OPTIMIZATION_HISTORY_ITEMS = 50
MAX_FAILED_ATTEMPTS_CONTEXT = 3

# Model Configuration
DEFAULT_MODEL = "openrouter/anthropic/claude-sonnet-4.5"
DEFAULT_EVALUATOR_MODEL = "openrouter/anthropic/claude-sonnet-4.5"

AVAILABLE_MODELS: Dict[str, str] = {
    "Claude Sonnet 4.5": "openrouter/anthropic/claude-sonnet-4.5",
    "Opus 4.1": "openrouter/anthropic/claude-opus-4.1",
    "Gemini 2.5 Flash": "openrouter/google/gemini-2.5-flash",
    "Gemini 2.5 Flash Lite": "openrouter/google/gemini-2.5-flash-lite",
    "Gemini 2.5 Pro": "openrouter/google/gemini-2.5-pro",
    "GPT-5": "openrouter/openai/gpt-5",
}

# DSPy 3.5 Adapter Configuration
DEFAULT_ADAPTER = "xml"
AVAILABLE_ADAPTERS: Dict[str, str] = {
    "XMLAdapter (Recommended for Free & Reasoning)": "xml",
    "JSONAdapter (Strict JSON Mode)": "json",
    "ChatAdapter (Legacy Markers)": "chat",
}

# Model catalog filter default
DEFAULT_FREE_MODELS_ONLY = True

# DSPy 3.5 Feature Defaults
DEFAULT_PARALLEL_ANGLES = True
DEFAULT_ENABLE_STREAMING = True
DEFAULT_USE_COMPILED_VOICE = True

# GEPA Compiler Defaults
GEPA_DEFAULT_BUDGET = 16
GEPA_MIN_BUDGET = 6
GEPA_MAX_BUDGET = 60
GEPA_MIN_EXAMPLES = 2

HOOK_ANGLES: List[str] = [
    "Contrarian / Bold Opinion — challenge a common assumption directly in line 1 without clichés like 'Unpopular opinion'.",
    "Direct Practical Takeaway — crisp, scannable lines leading with concrete specifics, numbers, or lessons.",
    "Pain-Point / Curiosity Gap — open with a sharp, relatable frustration that pulls the reader to keep reading.",
]

# API & Sampling Configuration
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_MAX_TOKENS = 16000

GENERATOR_BASE_TEMPERATURE = 0.7
GENERATOR_TEMP_STEP = 0.1
GENERATOR_MAX_TEMPERATURE = 1.1
EVALUATOR_TEMPERATURE = 0.0

# DSPy Refine & Retry Configuration
REFINE_MAX_ATTEMPTS = 3
EVALUATOR_MAX_RETRIES = 2

# Optimization Defaults
DEFAULT_ITERATIONS = 4
DEFAULT_PATIENCE = 2
DEFAULT_USE_CACHE = True

# Common AI preamble patterns to penalize in generation
AI_PREAMBLE_PREFIXES: List[str] = [
    "here is your",
    "here's your",
    "here is a ",
    "here's a ",
    "here is an improved",
    "here's an improved",
    "sure! here",
    "sure, here",
    "certainly! here",
    "certainly, here",
    "of course! here",
    "tweet:",
    "post:",
    "caption:",
    "إليك المنشور",
    "إليك التغريدة",
    "إليك الثريد",
    "تفضل المنشور",
    "تفضل التغريدة",
    "بالتأكيد! إليك",
    "بالتأكيد، إليك",
]

# Legacy Default Weighted Evaluation Categories (X Single & Thread)
DEFAULT_CATEGORIES: List[Dict[str, object]] = [
    {
        "name": "Engagement Potential",
        "description": "How likely users are to like, bookmark, repost, or reply",
        "weight": 1.5,
    },
    {
        "name": "Clarity & Readability",
        "description": "How crisp, scannable, and easy to understand the post is",
        "weight": 1.2,
    },
    {
        "name": "Human Voice & Authenticity",
        "description": "Sounds like a real person, free of generic AI phrasing and hype",
        "weight": 1.3,
    },
    {
        "name": "Relevance & Value",
        "description": "Delivers a concrete takeaway for the intended audience",
        "weight": 1.0,
    },
]

DEFAULT_THREAD_CATEGORIES: List[Dict[str, object]] = [
    {
        "name": "Hook Strength",
        "description": "First item creates a clear curiosity gap or promise that compels reading",
        "weight": 2.0,
    },
    {
        "name": "Flow & Transitions",
        "description": "Each part naturally leads into the next with open loops and zero abrupt jumps",
        "weight": 1.5,
    },
    {
        "name": "Pacing & Density",
        "description": "One focused idea per part with no filler or AI clichés",
        "weight": 1.0,
    },
    {
        "name": "Payoff & Clarity",
        "description": "Final part delivers on the hook's promise with a clear takeaway",
        "weight": 1.0,
    },
]

# UI Theme Colors
COLOR_PRIMARY = "#ff0000"
COLOR_BACKGROUND_DARK = "#1a1a1a"
COLOR_SUCCESS = "#00ff00"
COLOR_FAILURE = "#ff0000"
COLOR_NEUTRAL = "#ffffff"

# UI Configuration
PAGE_TITLE = "DSPy Social Content Optimizer v8"
PAGE_LAYOUT = "wide"
HISTORY_RECENT_INDICATOR = "🕐 "
HISTORY_RECENT_COUNT = 3
HISTORY_TRUNCATE_LENGTH = 75
MAIN_COL_INPUT = 2
MAIN_COL_STATS = 1
CHART_HEIGHT = 400
INPUT_HEIGHT = 130
ITERATION_SLEEP_TIME = 0.05
CATEGORY_DISPLAY_MAX_LENGTH = 30
CATEGORY_DISPLAY_TRUNCATION = "..."
CATEGORY_IMPROVEMENT_MAX_LENGTH = 50

# Error Messages
ERROR_GENERATION = "Content generation failed"
ERROR_EVALUATION = "Content evaluation failed"
ERROR_DSPy_INIT = "DSPy initialization failed"
ERROR_NO_API_KEY = (
    "OPENROUTER_API_KEY is required. Set it in your .env file or environment variables."
)
ERROR_SAVE_CATEGORIES = "Failed to save categories"
ERROR_LOAD_CATEGORIES = "Failed to load categories"
ERROR_SAVE_SETTINGS = "Failed to save settings"
ERROR_LOAD_SETTINGS = "Failed to load settings"
ERROR_SAVE_HISTORY = "Failed to save input history"
ERROR_LOAD_HISTORY = "Failed to load input history"
