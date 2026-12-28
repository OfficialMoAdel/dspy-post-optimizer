"""Typed invariant-preserving state controller for composer inputs, drafts, and pending transfers."""

from post_optimizer.ui.state.run_state import RunStateController
from post_optimizer.ui.state.types import SessionStateLike


class ComposerStateController:
    """Manages composer input and draft-transfer flat keys in Streamlit `session_state`."""

    def __init__(self, state: SessionStateLike) -> None:
        self._state = state

    def queue_input_transfer(self, text: str) -> None:
        """Queue text to populate the main composer textarea on the next Streamlit rerun."""
        self._state["_pending_input"] = text

    def queue_campaign_brief_transfer(self, brief: str) -> None:
        """Queue brief text to populate the weekly campaign textarea on the next rerun."""
        self._state["_pending_campaign_brief"] = brief

    def start_run_for_text(self, text: str) -> None:
        """Reset ephemeral run outputs, set the optimization target, and mark running (no-op if empty)."""
        stripped = (text or "").strip()
        if not stripped:
            return
        RunStateController(self._state).reset_run()
        self._state["optimizing_text"] = stripped
        self._state["optimization_running"] = True
