"""
Optimization loop manager bridging HillClimbingOptimizer / SurgicalThreadOptimizer with Streamlit UI (v8).
Handles live token streaming, stage status updates, accurate LM history token counts, and persistence.
"""

import time
from datetime import datetime
from typing import Any, Union

import streamlit as st

from post_optimizer.constants import ITERATION_SLEEP_TIME
from post_optimizer.core.hill_climbing import HillClimbingOptimizer, SurgicalThreadOptimizer
from post_optimizer.models import (
    OptimizationRecord,
    OptimizationStepResult,
    PlatformProfile,
    TokenUsage,
)
from post_optimizer.ui.session_state_manager import SessionStateManager
from post_optimizer.utils import add_optimization_record, save_optimization_history


class OptimizationManager:
    """Manages optimization loop execution, live streaming/progress updates, and persistence."""

    def __init__(
        self, optimizer: Union[HillClimbingOptimizer, SurgicalThreadOptimizer]
    ):
        self.optimizer = optimizer

    def _persist_run_record(
        self,
        input_text: str,
        platform: PlatformProfile,
        used_compiled_voice: bool,
        run_timestamp: str,
        record_inserted: bool,
    ) -> bool:
        """Persist or update the current run's winning record incrementally so interruptions never lose progress."""
        if not st.session_state.best_content or not st.session_state.scores_history:
            return record_inserted

        final_usage: TokenUsage = st.session_state.run_token_usage
        active_cats = st.session_state.platform_categories.get(
            platform.id, platform.default_categories
        )
        record = OptimizationRecord(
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
            adapter_used=st.session_state.adapter,
            used_compiled_voice=used_compiled_voice,
        )
        if record_inserted and st.session_state.optimization_history:
            st.session_state.optimization_history[0] = record
        else:
            st.session_state.optimization_history = add_optimization_record(
                st.session_state.optimization_history, record
            )
            record_inserted = True
        save_optimization_history(st.session_state.optimization_history)
        return record_inserted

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
        st.session_state.scores_history = []
        st.session_state.run_token_usage = TokenUsage()
        st.session_state.last_error = ""
        st.session_state.completion_message = ""

        early_stop = False
        error_count = 0
        last_step_error = ""
        non_baseline_steps = 0
        non_baseline_ok = 0
        run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        record_inserted = False

        self.optimizer.on_status = lambda msg: status_placeholder.markdown(msg)

        if live_preview_placeholder is not None:

            def _stream_cb(partial_text: str) -> None:
                with live_preview_placeholder.container():
                    st.caption(f"📡 Streaming live {platform.item_label.lower()}...")
                    st.info(partial_text + "▌")

            self.optimizer.on_stream_chunk = _stream_cb

        for step in self.optimizer.optimize(input_text):
            assert isinstance(step, OptimizationStepResult)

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
                    # Incrementally save winning output so user interruptions never lose progress
                    record_inserted = self._persist_run_record(
                        input_text=input_text,
                        platform=platform,
                        used_compiled_voice=used_compiled_voice,
                        run_timestamp=run_timestamp,
                        record_inserted=record_inserted,
                    )

            if "stats_placeholders" in st.session_state:
                placeholders = st.session_state.stats_placeholders
                placeholders["iteration"].write(f"**Iteration:** {step.iteration}")
                placeholders["score"].write(
                    f"**Best Weighted Score:** {st.session_state.best_score:.2f}"
                )
                placeholders["no_improvement"].write(
                    f"**No Improvement:** {step.patience_counter}/{patience}"
                )
                placeholders["temp"].write(
                    f"**Generator Temp:** {step.temperature_used:.1f}"
                )
                placeholders["tokens"].write(
                    f"**Tokens Used:** {cumulative_usage.formatted_summary()}"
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
                        st.caption(f"Live Best {platform.short_label}{idx_info}:")
                        for i, t in enumerate(step.best_content):
                            st.markdown(
                                f"**{platform.item_label} {i + 1}/{len(step.best_content)}** {t}"
                            )
                    elif isinstance(step.best_content, str):
                        st.caption(f"Live Best {platform.item_label}:")
                        st.info(step.best_content)

            time.sleep(ITERATION_SLEEP_TIME)

        final_usage: TokenUsage = st.session_state.run_token_usage

        # Surface errors honestly instead of faking a green success banner
        all_optimization_steps_failed = (
            error_count > 0 and non_baseline_steps > 0 and non_baseline_ok == 0
        )
        if all_optimization_steps_failed:
            st.session_state.completion_message = ""
            st.session_state.last_error = (
                f"Optimization stopped with {error_count} error(s) and no valid candidate evaluated. "
                f"Last error: {last_step_error}"
            )
            return

        # Persist final token total & iteration count for completed runs
        self._persist_run_record(
            input_text=input_text,
            platform=platform,
            used_compiled_voice=used_compiled_voice,
            run_timestamp=run_timestamp,
            record_inserted=record_inserted,
        )

        if error_count > 0:
            st.session_state.last_error = (
                f"{error_count} iteration(s) failed during optimization. "
                f"Last error: {last_step_error}"
            )

        reason = "Early stop (patience reached)" if early_stop else "Complete"
        voice_tag = " | 🧠 GEPA Voice" if used_compiled_voice else ""
        st.session_state.completion_message = (
            f"✓ **{platform.short_label} Optimization {reason}**{voice_tag} | "
            f"{st.session_state.iteration_count} iterations | "
            f"Best Weighted Score: **{st.session_state.best_score:.2f}** | "
            f"Tokens: **{final_usage.formatted_summary()}**"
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
            status_msg += " | ⚠️ Stopping early"
        elif step.is_baseline:
            status_msg += " | 📌 Baseline scored"
        elif step.is_improvement:
            status_msg += " | ✓ Improved!"
        else:
            status_msg += " | ✗ Rejected"

        status_placeholder.markdown(status_msg)
