"""
Centralized session state management for DSPy Tweet & Thread Optimizer v7.
"""

from typing import Any, Dict, List
import streamlit as st
from constants import (
    DEFAULT_ADAPTER,
    DEFAULT_ENABLE_STREAMING,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_ITERATIONS,
    DEFAULT_MODEL,
    DEFAULT_PARALLEL_ANGLES,
    DEFAULT_PATIENCE,
    DEFAULT_THREAD_LENGTH,
    DEFAULT_USE_CACHE,
    DEFAULT_USE_COMPILED_VOICE,
)
from models import CategoryConfig, OptimizationRecord, TokenUsage


class SessionStateManager:
    """Manages Streamlit session state initialization and updates."""

    STATE_DEFAULTS: Dict[str, Any] = {
        "mode": "single",
        "categories": [],
        "thread_categories": [],
        "best_content": "",
        "candidate_content": "",
        "best_score": 0.0,
        "iteration_count": 0,
        "optimization_running": False,
        "stop_requested": False,
        "scores_history": [],
        "selected_model": DEFAULT_MODEL,
        "evaluator_model": DEFAULT_EVALUATOR_MODEL,
        "adapter": DEFAULT_ADAPTER,
        "use_parallel_angles": DEFAULT_PARALLEL_ANGLES,
        "enable_streaming": DEFAULT_ENABLE_STREAMING,
        "use_compiled_voice": DEFAULT_USE_COMPILED_VOICE,
        "iterations": DEFAULT_ITERATIONS,
        "patience": DEFAULT_PATIENCE,
        "use_cache": DEFAULT_USE_CACHE,
        "thread_length": DEFAULT_THREAD_LENGTH,
        "add_numbering": True,
        "style_examples_text": "",
        "no_improvement_count": 0,
        "last_temperature": 0.7,
        "target_tweet_index": None,
        "run_token_usage": TokenUsage(),
        "parallel_candidates": [],
        "generator_inputs": {},
        "evaluator_inputs": {},
        "input_history": [],
        "optimization_history": [],
        "optimizing_text": "",
        "main_text_input": "",
        "history_selector": "",
        "run_seed": 0,
        "completion_message": "",
        "gepa_custom_examples": "",
        "gepa_last_message": "",
    }

    @classmethod
    def initialize(
        cls,
        categories: List[CategoryConfig],
        thread_categories: List[CategoryConfig],
        input_history: List[str],
        optimization_history: List[OptimizationRecord],
        settings: Dict[str, Any],
    ) -> None:
        if "categories" not in st.session_state:
            st.session_state.categories = categories
        if "thread_categories" not in st.session_state:
            st.session_state.thread_categories = thread_categories
        if "input_history" not in st.session_state:
            st.session_state.input_history = input_history
        if "optimization_history" not in st.session_state:
            st.session_state.optimization_history = optimization_history

        if "selected_model" not in st.session_state:
            st.session_state.selected_model = settings.get("selected_model", DEFAULT_MODEL)
        if "evaluator_model" not in st.session_state:
            st.session_state.evaluator_model = settings.get(
                "evaluator_model", st.session_state.selected_model or DEFAULT_EVALUATOR_MODEL
            )
        if "adapter" not in st.session_state:
            st.session_state.adapter = settings.get("adapter", DEFAULT_ADAPTER)
        if "use_parallel_angles" not in st.session_state:
            st.session_state.use_parallel_angles = settings.get("use_parallel_angles", DEFAULT_PARALLEL_ANGLES)
        if "enable_streaming" not in st.session_state:
            st.session_state.enable_streaming = settings.get("enable_streaming", DEFAULT_ENABLE_STREAMING)
        if "use_compiled_voice" not in st.session_state:
            st.session_state.use_compiled_voice = settings.get("use_compiled_voice", DEFAULT_USE_COMPILED_VOICE)
        if "iterations" not in st.session_state:
            st.session_state.iterations = settings.get("iterations", DEFAULT_ITERATIONS)
        if "patience" not in st.session_state:
            st.session_state.patience = settings.get("patience", DEFAULT_PATIENCE)
        if "use_cache" not in st.session_state:
            st.session_state.use_cache = settings.get("use_cache", DEFAULT_USE_CACHE)

        skip_keys = {
            "categories",
            "thread_categories",
            "input_history",
            "optimization_history",
            "selected_model",
            "evaluator_model",
            "adapter",
            "use_parallel_angles",
            "enable_streaming",
            "use_compiled_voice",
            "iterations",
            "patience",
            "use_cache",
        }
        for key, default_value in cls.STATE_DEFAULTS.items():
            if key not in st.session_state and key not in skip_keys:
                st.session_state[key] = default_value

    @classmethod
    def reset_optimization_state(cls) -> None:
        st.session_state.best_content = [] if st.session_state.get("mode") == "thread" else ""
        st.session_state.candidate_content = [] if st.session_state.get("mode") == "thread" else ""
        st.session_state.best_score = 0.0
        st.session_state.iteration_count = 0
        st.session_state.scores_history = []
        st.session_state.no_improvement_count = 0
        st.session_state.target_tweet_index = None
        st.session_state.run_token_usage = TokenUsage()
        st.session_state.parallel_candidates = []
        st.session_state.generator_inputs = {}
        st.session_state.evaluator_inputs = {}
        st.session_state.completion_message = ""
        st.session_state.stop_requested = False

    @classmethod
    def get(cls, key: str, default: Any = None) -> Any:
        return st.session_state.get(key, default)

    @classmethod
    def set(cls, key: str, value: Any) -> None:
        st.session_state[key] = value

    @classmethod
    def update(cls, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            st.session_state[key] = value
