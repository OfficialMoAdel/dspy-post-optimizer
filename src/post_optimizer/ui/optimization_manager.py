"""
Optimization loop manager bridging any `ContentOptimizer` (Pairwise, HillClimbing,
SurgicalThread, or legacy `.run()`/`.optimize()` stub) with Streamlit UI.
Handles live streaming, stage status updates, isolated token + USD cost tracking, and persistence
through `post_optimizer.services.runs` (zero `isinstance` branching, zero `utils` imports).
"""

import time
from datetime import datetime
from typing import Any, List, Union

import streamlit as st

from post_optimizer.constants import DEFAULT_WORKSPACE_ID, ITERATION_SLEEP_TIME
from post_optimizer.core.optimizer_contract import adapt_optimizer
from post_optimizer.models import (
    OptimizationOutcome,
    OptimizationRecord,
    OptimizationStepResult,
    PlatformProfile,
    TokenUsage,
)
from post_optimizer.services.runs import prepend_optimization_record, sync_runs
from post_optimizer.ui.session_state_manager import SessionStateManager


def _has_text_content(value: Union[str, List[str]]) -> bool:
    """Return True if single-post text or multi-part sequence has non-whitespace content."""
    if isinstance(value, list):
        return any(str(p).strip() for p in value)
    return bool(str(value or "").strip())


def stopped_by_user_message(platform: PlatformProfile) -> str:
    """Return the canonical user-facing stop banner for `platform`."""
    return f"⏹ **{platform.short_label} Optimization stopped by user.**"


class OptimizationManager:
    """Manages optimization execution, live streaming/progress updates, and persistence."""

    def __init__(self, optimizer: object) -> None:
        self.optimizer = optimizer

    def _persist_run_record(
        self,
        input_text: str,
        platform: PlatformProfile,
        used_compiled_voice: bool,
        run_timestamp: str,
        record_inserted: bool,
    ) -> bool:
        """Persist or update the current run's winning record incrementally."""
        if not st.session_state.best_content:
            return record_inserted

        final_usage: TokenUsage = st.session_state.run_token_usage
        active_cats = st.session_state.platform_categories.get(
            platform.id, platform.default_categories
        )
        workspace_id = st.session_state.get("active_workspace_id", DEFAULT_WORKSPACE_ID)
        record = OptimizationRecord(
            workspace_id=workspace_id,
            timestamp=run_timestamp,
            mode="thread" if platform.kind == "multi" else "single",
            platform_id=platform.id,
            input_text=input_text,
            best_output=st.session_state.best_content,
            best_score=round(st.session_state.best_score, 2),
            iterations_run=st.session_state.iteration_count,
            generator_model=st.session_state.selected_model,
            evaluator_model=st.session_state.evaluator_model,
            categories=[c.name for c in active_cats],
            total_tokens=final_usage.total_tokens,
            cost_usd=final_usage.cost_usd,
            adapter_used=st.session_state.adapter,
            used_compiled_voice=used_compiled_voice,
        )
        if record_inserted and st.session_state.optimization_history:
            prev_id = getattr(st.session_state.optimization_history[0], "id", None)
            if prev_id is not None:
                record = record.model_copy(update={"id": prev_id})
            st.session_state.optimization_history[0] = record
        else:
            st.session_state.optimization_history = prepend_optimization_record(
                st.session_state.optimization_history, record
            )
            record_inserted = True
        persisted = sync_runs(
            st.session_state.optimization_history,
            workspace_id=workspace_id,
        )
        if persisted:
            st.session_state.optimization_history = persisted
            if persisted[0].id is not None:
                st.session_state.current_run_id = persisted[0].id
        return record_inserted

    @staticmethod
    def _record_empty_outcome(
        outcome: OptimizationOutcome,
        *,
        early_stop_message: str,
        empty_error_message: str,
    ) -> None:
        """Propagate token usage, errors, and stop/empty messages when no draft was produced."""
        if outcome.usage.total_tokens > 0 or outcome.usage.calls > 0:
            st.session_state.run_token_usage = outcome.usage
        if outcome.last_error:
            st.session_state.last_error = outcome.last_error
        if outcome.early_stopped:
            st.session_state.completion_message = early_stop_message
        else:
            st.session_state.completion_message = ""
            if not outcome.last_error:
                st.session_state.last_error = empty_error_message

    def _finalize_single_shot(
        self,
        outcome: OptimizationOutcome,
        *,
        input_text: str,
        platform: PlatformProfile,
        progress_placeholder: Any,
        used_compiled_voice: bool,
        run_timestamp: str,
    ) -> None:
        has_content = _has_text_content(outcome.best_content)
        if not has_content:
            self._record_empty_outcome(
                outcome,
                early_stop_message=stopped_by_user_message(platform),
                empty_error_message=(
                    f"Optimization produced empty output for {platform.short_label}."
                ),
            )
            return

        progress_placeholder.progress(1.0)
        best_score = (
            outcome.evaluation.weighted_score()
            if outcome.evaluation is not None
            else 0.0
        )
        SessionStateManager.update(
            iteration_count=1,
            no_improvement_count=0,
            last_temperature=0.7,
            target_tweet_index=None,
            run_token_usage=outcome.usage,
            generator_inputs=outcome.generator_inputs,
            evaluator_inputs=outcome.evaluator_inputs,
            best_content=outcome.best_content,
            candidate_content=outcome.best_content,
            best_score=best_score,
            parallel_candidates=outcome.candidates,
            selected_angle_index=outcome.winner_index,
            pairwise_matchups=outcome.matchups,
        )
        if outcome.evaluation is not None:
            st.session_state.scores_history = [outcome.evaluation]

        self._persist_run_record(
            input_text=input_text,
            platform=platform,
            used_compiled_voice=used_compiled_voice,
            run_timestamp=run_timestamp,
            record_inserted=False,
        )

        score_note = f" | Score: **{best_score:.2f}**" if best_score > 0 else ""
        voice_tag = " | 🧠 Voice Profile" if used_compiled_voice else ""
        strategy_tag = outcome.strategy_label or (
            "Pairwise 3-Angle" if outcome.candidates else "Single-Shot"
        )
        angles_note = (
            f" | {len(outcome.candidates)} valid angles" if outcome.candidates else ""
        )
        if outcome.last_error:
            st.session_state.last_error = outcome.last_error
        if outcome.early_stopped:
            st.session_state.completion_message = (
                f"⏹ **{platform.short_label} Stopped early ({strategy_tag}) — kept best draft**"
                f"{score_note} | Usage: **{outcome.usage.formatted_summary()}**"
            )
        else:
            st.session_state.completion_message = (
                f"✓ **{platform.short_label} Ready ({strategy_tag})**{voice_tag}"
                f"{angles_note}{score_note} | "
                f"Usage: **{outcome.usage.formatted_summary()}**"
            )

    def run_optimization(
        self,
        input_text: str,
        platform: PlatformProfile,
        iterations: int,
        patience: int,
        progress_placeholder: Any,
        status_placeholder: Any,
        live_preview_placeholder: Any = None,
        used_compiled_voice: bool = False,
    ) -> None:
        SessionStateManager.run().prepare_new_execution()

        early_stop = False
        error_count = 0
        last_step_error = ""
        non_baseline_steps = 0
        non_baseline_ok = 0
        steps_seen = 0
        run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        record_inserted = False

        progress_placeholder.progress(0.25)

        def _on_status(msg: str) -> None:
            status_placeholder.markdown(msg)

        on_token = None
        if live_preview_placeholder is not None:

            def _stream_cb(partial_text: str) -> None:
                with live_preview_placeholder.container():
                    st.caption(f"Streaming {platform.item_label.lower()}...")
                    st.info(partial_text + "▌")

            on_token = _stream_cb

        def _on_step(step: OptimizationStepResult) -> None:
            nonlocal early_stop, error_count, last_step_error
            nonlocal non_baseline_steps, non_baseline_ok, record_inserted, steps_seen
            steps_seen += 1

            cumulative_usage = st.session_state.run_token_usage + step.step_usage
            updates = dict(
                iteration_count=step.iteration,
                no_improvement_count=step.patience_counter,
                last_temperature=step.temperature_used,
                target_tweet_index=step.target_tweet_index,
                run_token_usage=cumulative_usage,
                generator_inputs=step.generator_inputs,
                evaluator_inputs=step.evaluator_inputs,
                best_content=step.best_content,
                candidate_content=step.candidate_content,
            )
            if step.parallel_candidates:
                updates["parallel_candidates"] = step.parallel_candidates

            SessionStateManager.update(**updates)

            if not step.is_baseline:
                non_baseline_steps += 1

            if step.error:
                error_count += 1
                last_step_error = step.error
            else:
                if not step.is_baseline:
                    non_baseline_ok += 1
                st.session_state.scores_history.append(step.evaluation)
                if step.is_improvement:
                    SessionStateManager.set(
                        "best_score", step.evaluation.weighted_score()
                    )
                    record_inserted = self._persist_run_record(
                        input_text=input_text,
                        platform=platform,
                        used_compiled_voice=used_compiled_voice,
                        run_timestamp=run_timestamp,
                        record_inserted=record_inserted,
                    )

            if step.patience_counter >= patience:
                early_stop = True

            self._update_progress_display(
                step=step,
                platform=platform,
                iterations=iterations,
                patience=patience,
                early_stop=early_stop,
                progress_placeholder=progress_placeholder,
                status_placeholder=status_placeholder,
            )

            if live_preview_placeholder is not None and not step.error:
                with live_preview_placeholder.container():
                    if platform.kind == "multi" and isinstance(step.best_content, list):
                        idx_info = (
                            f" (refined {platform.item_label.lower()} #{step.target_tweet_index + 1})"
                            if step.target_tweet_index is not None
                            else (
                                " (initial draft + parallel hook)"
                                if step.parallel_candidates
                                else " (initial draft)"
                            )
                        )
                        st.caption(f"Current best {platform.short_label}{idx_info}:")
                        for i, t in enumerate(step.best_content):
                            st.markdown(
                                f"**{platform.item_label} {i + 1}/{len(step.best_content)}** {t}"
                            )
                    elif isinstance(step.best_content, str):
                        st.caption(f"Current best {platform.item_label}:")
                        st.info(step.best_content)

            time.sleep(ITERATION_SLEEP_TIME)

        adapted = adapt_optimizer(self.optimizer)
        outcome = adapted.execute(
            input_text,
            on_step=_on_step,
            on_status=_on_status,
            on_token=on_token,
            should_stop=lambda: bool(st.session_state.get("stop_requested", False)),
        )

        if outcome.execution_mode == "single_shot":
            self._finalize_single_shot(
                outcome,
                input_text=input_text,
                platform=platform,
                progress_placeholder=progress_placeholder,
                used_compiled_voice=used_compiled_voice,
                run_timestamp=run_timestamp,
            )
            return

        if steps_seen == 0:
            if _has_text_content(outcome.best_content):
                self._finalize_single_shot(
                    outcome,
                    input_text=input_text,
                    platform=platform,
                    progress_placeholder=progress_placeholder,
                    used_compiled_voice=used_compiled_voice,
                    run_timestamp=run_timestamp,
                )
                return
            self._record_empty_outcome(
                outcome,
                early_stop_message=(
                    f"⏹ **{platform.short_label} Optimization stopped before first step.**"
                ),
                empty_error_message=(
                    f"Optimization produced no steps for {platform.short_label}."
                ),
            )
            return

        final_usage: TokenUsage = (
            outcome.usage
            if outcome.usage.total_tokens > 0 or outcome.usage.calls > 0
            else st.session_state.run_token_usage
        )
        st.session_state.run_token_usage = final_usage
        final_error_count = outcome.error_count if outcome.error_count else error_count
        final_last_error = outcome.last_error or last_step_error
        final_early_stop = bool(outcome.early_stopped or early_stop)

        all_optimization_steps_failed = (
            final_error_count > 0 and non_baseline_steps > 0 and non_baseline_ok == 0
        )
        if all_optimization_steps_failed:
            st.session_state.completion_message = ""
            st.session_state.last_error = (
                f"Optimization stopped with {final_error_count} error(s) and no valid candidate evaluated. "
                f"Last error: {final_last_error}"
            )
            return

        self._persist_run_record(
            input_text=input_text,
            platform=platform,
            used_compiled_voice=used_compiled_voice,
            run_timestamp=run_timestamp,
            record_inserted=record_inserted,
        )

        if final_error_count > 0:
            st.session_state.last_error = (
                f"{final_error_count} iteration(s) failed during optimization. "
                f"Last error: {final_last_error}"
            )

        reason = (
            "Stopped by user"
            if st.session_state.get("stop_requested")
            else ("Early stop (patience reached)" if final_early_stop else "Complete")
        )
        voice_tag = " | 🧠 Voice Profile" if used_compiled_voice else ""
        st.session_state.completion_message = (
            f"✓ **{platform.short_label} Optimization {reason}**{voice_tag} | "
            f"{st.session_state.iteration_count} iterations | "
            f"Best Weighted Score: **{st.session_state.best_score:.2f}** | "
            f"Usage: **{final_usage.formatted_summary()}**"
        )

    def _update_progress_display(
        self,
        step: OptimizationStepResult,
        platform: PlatformProfile,
        iterations: int,
        patience: int,
        early_stop: bool,
        progress_placeholder: Any,
        status_placeholder: Any,
    ) -> None:
        progress_val = min(1.0, max(0.0, step.iteration / max(1, iterations)))
        progress_placeholder.progress(progress_val)

        current_score = step.evaluation.weighted_score()
        target_tag = (
            f" | Refining {platform.item_label} #{step.target_tweet_index + 1}"
            if step.target_tweet_index is not None
            else (" | Baseline" if step.is_baseline else "")
        )
        parallel_tag = " | ⚡ 3-Angle Synthesis" if step.parallel_candidates else ""

        status_msg = (
            f"**Iteration {step.iteration}/{iterations}**{target_tag}{parallel_tag} | "
            f"Candidate: {current_score:.2f} | "
            f"Best: {st.session_state.best_score:.2f} | "
            f"Patience: {step.patience_counter}/{patience}"
        )
        if step.error:
            status_msg = (
                f"**Iteration {step.iteration}/{iterations}**{target_tag} | "
                f"❌ Error: {step.error}"
            )
        elif early_stop:
            status_msg += " | Stopping early"
        elif step.is_baseline:
            status_msg += " | Baseline scored"
        elif step.is_improvement:
            status_msg += " | Improved"
        else:
            status_msg += " | Rejected"

        status_placeholder.markdown(status_msg)
