"""Typed invariant-preserving state controller for optimization run execution and telemetry."""

from typing import Any

from post_optimizer.constants import DEFAULT_PLATFORM_ID
from post_optimizer.models import TokenUsage
from post_optimizer.platforms import get_platform_profile


class RunStateController:
    """Manages optimization run flat keys in Streamlit `session_state`."""

    def __init__(self, state: Any) -> None:
        self._state = state

    def reset_run(self) -> None:
        """Reset all ephemeral optimization outputs matching the active platform's single/multi kind."""
        prof = get_platform_profile(
            self._state.get("platform_id", DEFAULT_PLATFORM_ID)
        )
        empty_content: Any = [] if prof.kind == "multi" else ""
        self._state["best_content"] = empty_content
        self._state["candidate_content"] = list(empty_content) if isinstance(empty_content, list) else ""
        self._state["best_score"] = 0.0
        self._state["iteration_count"] = 0
        self._state["scores_history"] = []
        self._state["no_improvement_count"] = 0
        self._state["target_tweet_index"] = None
        self._state["run_token_usage"] = TokenUsage()
        self._state["parallel_candidates"] = []
        self._state["selected_angle_index"] = 0
        self._state["pairwise_matchups"] = []
        self._state["route_recommendation"] = None
        self._state["cascade_drafts"] = []
        self._state["cascade_usage"] = TokenUsage()
        self._state["current_run_id"] = None
        self._state["generator_inputs"] = {}
        self._state["evaluator_inputs"] = {}
        self._state["editing_anchor"] = False
        self._state["show_copy_box"] = False
        self._state["completion_message"] = ""
        self._state["last_error"] = ""
        self._state["steer_notice"] = ""
        self._state["stop_requested"] = False

    def prepare_new_execution(self) -> None:
        """Clear transient counters and notices at the start of an optimization pass."""
        self._state["scores_history"] = []
        self._state["run_token_usage"] = TokenUsage()
        self._state["last_error"] = ""
        self._state["completion_message"] = ""
        self._state["pairwise_matchups"] = []
