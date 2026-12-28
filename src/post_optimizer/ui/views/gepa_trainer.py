"""GEPA voice compiler tab view."""


from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st

from post_optimizer.constants import (
    DEFAULT_WORKSPACE_ID,
    GEPA_DEFAULT_BUDGET,
    GEPA_MAX_BUDGET,
    GEPA_MIN_BUDGET,
    GEPA_MIN_EXAMPLES,
    OUTCOME_TAG_WEAK,
)
from post_optimizer.core.voice_learning import is_real_world_winner
from post_optimizer.lm_factory import get_dspy_adapter
from post_optimizer.models import (
    PersonaPreset,
)
from post_optimizer.platforms import get_platform_profile
from post_optimizer.services.voice import (
    build_gepa_dataset,
    compile_and_register_voice_profile,
    is_gepa_available,
)
from post_optimizer.services.voice import (
    delete_compiled_voice_profile as delete_compiled_profile,
)
from post_optimizer.shared.text import (
    parse_style_examples_text,
)
from post_optimizer.ui.cache import (
    cached_get_profile_info,
    get_cached_dspy_lm,
    get_cached_evaluator_lm,
)


def render_gepa_trainer_tab(
    available_models: Dict[str, str],
    gen_model: str,
    eval_model: str,
    adapter_key: str,
    active_platforms: List[str],
    persona: PersonaPreset,
    language: str,
    arabic_dialect: str = "professional_modern",
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    fact_vault_text: str = "",
    banned_phrases: Optional[List[str]] = None,
) -> None:
    """GEPA Voice Profile compiler tab without leaking raw OS filesystem paths."""
    st.subheader("Compile platform voice profiles with dspy.GEPA")
    st.markdown(
        "Compile dedicated prompt instructions for any active platform. "
        "Provide **3 to 8 diverse raw notes** separated by a line with `---` so GEPA generalizes your voice."
    )

    gepa_ok, gepa_msg = is_gepa_available()
    if not gepa_ok:
        st.warning(gepa_msg)

    if st.session_state.get("gepa_last_message"):
        st.success(st.session_state.gepa_last_message)
        st.session_state.gepa_last_message = ""

    col_left, col_right = st.columns([2, 1])

    with col_left:
        target_pid = (
            st.selectbox(
                "Target platform voice profile",
                options=active_platforms,
                format_func=lambda pid: get_platform_profile(pid).name,
                key="gepa_target_platform_select",
            )
            or active_platforms[0]
        )
        target_prof = get_platform_profile(target_pid)
        active_cats = st.session_state.platform_categories.get(
            target_pid, target_prof.default_categories
        )

        matching_history = [
            rec
            for rec in st.session_state.optimization_history
            if (rec.platform_id or ("x_thread" if rec.mode == "thread" else "x_single"))
            == target_pid
            and rec.outcome_tag != OUTCOME_TAG_WEAK
        ]
        real_winners_count = sum(
            1 for rec in matching_history if is_real_world_winner(rec)
        )
        use_history = st.checkbox(
            f"Include {len(matching_history)} saved {target_prof.short_label} runs "
            f"({real_winners_count} human-edited / high-engagement winners)",
            value=len(matching_history) > 0,
            key="gepa_use_history",
        )

        custom_text = st.text_area(
            "Add diverse raw concepts or past posts (separated by a line with ---)",
            placeholder="Raw idea or post #1...\n\n---\n\nRaw idea or post #2...\n\n---\n\nRaw idea or post #3...",
            height=150,
            key="gepa_custom_examples",
        )

        history_subset = matching_history if use_history else []
        style_examples = parse_style_examples_text(st.session_state.style_examples_text)
        dataset = build_gepa_dataset(
            platform_id=target_pid,
            history_records=history_subset,
            custom_examples_text=custom_text,
            categories=active_cats,
            persona=persona,
            language=language,
            arabic_dialect=arabic_dialect,
            style_examples=style_examples,
            fact_vault_text=fact_vault_text,
        )
        st.caption(
            f"Prepared **{len(dataset)}** training examples (minimum required: {GEPA_MIN_EXAMPLES})."
        )

        model_names = list(available_models.keys())
        model_values = list(available_models.values())
        default_refl_idx = (
            model_values.index(gen_model) if gen_model in model_values else 0
        )

        refl_name = (
            st.selectbox(
                "Reflection LM",
                options=model_names,
                index=default_refl_idx,
                key="gepa_reflection_model",
            )
            or model_names[0]
        )
        reflection_model_id = available_models[refl_name]

        budget = st.slider(
            "GEPA budget (max_metric_calls)",
            min_value=GEPA_MIN_BUDGET,
            max_value=GEPA_MAX_BUDGET,
            value=GEPA_DEFAULT_BUDGET,
            step=2,
        )

        can_compile = (
            gepa_ok and len(dataset) >= GEPA_MIN_EXAMPLES and len(active_cats) > 0
        )
        if st.button(
            "Compile & save voice profile",
            type="primary",
            width="stretch",
            disabled=not can_compile,
        ):
            with st.spinner(
                f"Running dspy.GEPA for {target_prof.name} ({budget} metric calls)..."
            ):
                try:
                    gen_lm = get_cached_dspy_lm(
                        gen_model, use_cache=st.session_state.use_cache
                    )
                    eval_lm = get_cached_evaluator_lm(
                        eval_model, use_cache=st.session_state.use_cache
                    )
                    refl_lm = get_cached_dspy_lm(
                        reflection_model_id, temperature=0.8, use_cache=False
                    )
                    adapter = get_dspy_adapter(adapter_key)

                    profile_info, usage = compile_and_register_voice_profile(
                        platform_id=target_pid,
                        trainset=dataset,
                        categories=active_cats,
                        generator_lm=gen_lm,
                        evaluator_lm=eval_lm,
                        reflection_lm=refl_lm,
                        adapter=adapter,
                        max_metric_calls=budget,
                        workspace_id=workspace_id,
                        dialect=arabic_dialect,
                        banned_phrases=banned_phrases,
                        trained_on_count=len(dataset),
                    )
                    score_note = ""
                    if (
                        profile_info.baseline_val_score is not None
                        and profile_info.best_val_score is not None
                    ):
                        score_note = (
                            f" | {profile_info.eval_split_label}: "
                            f"{profile_info.baseline_val_score:.2f} -> **{profile_info.best_val_score:.2f}**"
                        )
                    profile_file = Path(profile_info.path).name
                    st.session_state.gepa_last_message = (
                        f"Compiled & saved `{profile_file}` ({profile_info.num_examples} train"
                        + (
                            f" / {profile_info.val_examples} val"
                            if profile_info.val_examples > 0
                            else ""
                        )
                        + f"){score_note} | Usage: **{usage.formatted_summary()}**"
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"GEPA compilation failed: {str(e)}")

    with col_right:
        st.subheader("Saved profile status")
        info = cached_get_profile_info(target_pid, workspace_id=workspace_id)
        profile_name = Path(info.path).name
        if info.exists:
            st.success(f"Active profile: `{profile_name}`")
            st.write(f"**Saved:** {info.saved_at or 'Unknown'}")
            split_txt = (
                f"{info.num_examples} train / {info.val_examples} holdout val"
                if info.val_examples > 0
                else f"{info.num_examples} train"
            )
            st.write(
                f"**Examples:** {split_txt} | **Budget:** {info.budget_calls} calls"
            )
            if info.baseline_val_score is not None and info.best_val_score is not None:
                st.write(
                    f"**{info.eval_split_label}:** {info.baseline_val_score:.2f} -> **{info.best_val_score:.2f}** "
                    f"({info.candidates_explored} candidates)"
                )
            st.write(f"**Reflection LM:** `{info.reflection_model}`")
            if info.learned_instructions:
                with st.expander("Learned instructions", expanded=True):
                    st.code(info.learned_instructions, language=None, wrap_lines=True)
            if st.button("Delete compiled profile", width="stretch"):
                delete_compiled_profile(target_pid, workspace_id=workspace_id)
                st.session_state.gepa_last_message = f"Deleted `{profile_name}`."
                st.rerun()
        else:
            st.info(
                f"No compiled profile yet (`{profile_name}`). "
                "Add 2+ examples on the left and click Compile & save."
            )
