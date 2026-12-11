"""
Central configuration and constants for DSPy Tweet & Thread Optimizer v7 (DSPy 3.5).
"""

from typing import Dict, List

# Tweet & Thread Configuration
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

# File & Directory Paths
CATEGORIES_FILE = "categories.json"
THREAD_CATEGORIES_FILE = "thread_categories.json"
SETTINGS_FILE = "settings.json"
HISTORY_FILE = "input_history.json"
OPTIMIZATION_HISTORY_FILE = "optimization_history.json"
COMPILED_PROFILES_DIR = "compiled_profiles"

# Extensible profile map (ready for future platforms in v8: linkedin, instagram, facebook)
PROFILE_FILENAMES: Dict[str, str] = {
    "single": "x_single_voice.json",
    "thread": "x_thread_voice.json",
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
    "BAMLAdapter (Compact Pydantic Schemas)": "baml",
    "JSONAdapter (Strict JSON Mode)": "json",
    "ChatAdapter (Legacy Markers)": "chat",
}

# DSPy 3.5 Feature Defaults
DEFAULT_PARALLEL_ANGLES = True
DEFAULT_ENABLE_STREAMING = True
DEFAULT_USE_COMPILED_VOICE = True

# GEPA Compiler Defaults
GEPA_DEFAULT_BUDGET = 12
GEPA_MIN_BUDGET = 6
GEPA_MAX_BUDGET = 60
GEPA_MIN_EXAMPLES = 2

HOOK_ANGLES: List[str] = [
    "Contrarian / Bold Opinion — challenge a common assumption directly in line 1 without clichés like 'Unpopular opinion'.",
    "Direct Practitioner Takeaway — crisp, scannable lines leading with concrete tools, numbers, or lessons.",
    "Pain-Point / Curiosity Gap — open with a sharp, relatable frustration that pulls the reader to keep reading.",
]

# API & Sampling Configuration
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_MAX_TOKENS = 16000

GENERATOR_BASE_TEMPERATURE = 0.7
GENERATOR_TEMP_STEP = 0.1
GENERATOR_MAX_TEMPERATURE = 1.1
EVALUATOR_TEMPERATURE = 0.0  # Deterministic judging

# DSPy Refine & Retry Configuration
REFINE_MAX_ATTEMPTS = 3
EVALUATOR_MAX_RETRIES = 2

# Optimization Defaults
DEFAULT_ITERATIONS = 4
DEFAULT_PATIENCE = 2
DEFAULT_USE_CACHE = True

# Common AI preamble patterns to penalize in tweet generation
AI_PREAMBLE_PREFIXES: List[str] = [
    "here is your tweet",
    "here's your tweet",
    "here is an improved tweet",
    "here's an improved tweet",
    "sure! here",
    "tweet:",
]

# Default Weighted Evaluation Categories (Single Tweet)
DEFAULT_CATEGORIES: List[Dict[str, object]] = [
    {
        "name": "Engagement Potential",
        "description": "How likely users are to like, bookmark, repost, or reply",
        "weight": 1.5,
    },
    {
        "name": "Clarity & Readability",
        "description": "How crisp, scannable, and easy to understand the tweet is",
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

# Default Weighted Evaluation Categories (Thread Mode)
DEFAULT_THREAD_CATEGORIES: List[Dict[str, object]] = [
    {
        "name": "Hook Strength",
        "description": "First tweet creates a clear curiosity gap or promise that compels reading",
        "weight": 2.0,
    },
    {
        "name": "Flow & Transitions",
        "description": "Each tweet naturally leads into the next with open loops and zero abrupt jumps",
        "weight": 1.5,
    },
    {
        "name": "Pacing & Density",
        "description": "One focused idea per tweet with no filler or AI clichés",
        "weight": 1.0,
    },
    {
        "name": "Payoff & Clarity",
        "description": "Final tweet delivers on the hook's promise with a clear takeaway",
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
PAGE_TITLE = "DSPy Tweet & Thread Optimizer v7"
PAGE_LAYOUT = "wide"
HISTORY_RECENT_INDICATOR = "🕐 "
HISTORY_RECENT_COUNT = 3
HISTORY_TRUNCATE_LENGTH = 75
SIDEBAR_COL_CATEGORY = 4
SIDEBAR_COL_DELETE = 1
MAIN_COL_INPUT = 2
MAIN_COL_STATS = 1
CHART_HEIGHT = 400
INPUT_HEIGHT = 120
ITERATION_SLEEP_TIME = 0.05
CATEGORY_DISPLAY_MAX_LENGTH = 30
CATEGORY_DISPLAY_TRUNCATION = "..."
CATEGORY_IMPROVEMENT_MAX_LENGTH = 50

# Error Messages
ERROR_PARSING = "Evaluation parsing mismatch"
ERROR_VALIDATION = "Evaluation validation error"
ERROR_GENERATION = "Tweet generation failed"
ERROR_EVALUATION = "Tweet evaluation failed"
ERROR_DSPy_INIT = "DSPy initialization failed"
ERROR_NO_API_KEY = "OPENROUTER_API_KEY is required. Set it in your .env file or environment variables."
ERROR_SAVE_CATEGORIES = "Failed to save categories"
ERROR_LOAD_CATEGORIES = "Failed to load categories"
ERROR_SAVE_SETTINGS = "Failed to save settings"
ERROR_LOAD_SETTINGS = "Failed to load settings"
ERROR_SAVE_HISTORY = "Failed to save input history"
ERROR_LOAD_HISTORY = "Failed to load input history"
