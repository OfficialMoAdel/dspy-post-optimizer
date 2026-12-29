"""Sidebar configuration controller returning a frozen `StudioRuntimeConfig`."""

from pathlib import Path
from typing import Dict

import streamlit as st

from post_optimizer.constants import (
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_VOICE_STRATEGY,
    DEFAULT_WARMTH_LEVEL,
    DEFAULT_WORKSPACE_ID,
    LANGUAGE_OPTIONS,
    MAX_THREAD_LENGTH,
    MIN_THREAD_LENGTH,
    VOICE_STRATEGIES,
    WARMTH_LEVEL_ORDER,
)
from post_optimizer.lm_factory import get_available_adapters
from post_optimizer.models import ModelPricing
from post_optimizer.platforms import (
    ARABIC_DIALECT_PRESETS,
    PERSONA_PRESETS,
    PLATFORM_PROFILES,
    WARMTH_LEVEL_PRESETS,
    get_persona_preset,
    get_platform_profile,
    get_warmth_preset,
)
from post_optimizer.services.diagnostics import get_storage_status
from post_optimizer.services.packs import list_packs as list_register_packs
from post_optimizer.services.runs import export_all_json as export_database_json
from post_optimizer.services.workspaces import (
    create_workspace,
    delete_workspace,
    get_workspace,
    list_workspaces,
    upsert_workspace,
)
from post_optimizer.ui.runtime_config import StudioRuntimeConfig, UiRuntimeDeps
from post_optimizer.ui.session_state_manager import SessionStateManager
from post_optimizer.ui.views.styles import render_category_management


def _safe_index(value: str, mapping: Dict[str, str]) -> int:
    values = list(mapping.values())
    return values.index(value) if value in values else 0


def render_sidebar_configuration(deps: UiRuntimeDeps) -> StudioRuntimeConfig:
    with st.sidebar:
        is_lab = st.session_state.studio_mode == "lab"
        st.header("Studio setup" if not is_lab else "DSPy Lab setup")

        # Workspace Switcher (multi-brand / client isolation)
        workspaces = list_workspaces()
        if not workspaces:
            st.error("No workspaces available in storage.")
            st.stop()
        ws_by_id = {w.id: w for w in workspaces}
        current_ws_id = st.session_state.get(
            "active_workspace_id", DEFAULT_WORKSPACE_ID
        )
        if current_ws_id not in ws_by_id:
            fallback_ws = ws_by_id.get(DEFAULT_WORKSPACE_ID) or workspaces[0]
            deps.switch_active_workspace(fallback_ws)
            st.rerun()

        ws_ids = list(ws_by_id.keys())
        pending_ws_id = st.session_state.pop("_pending_workspace_id", None)
        if pending_ws_id and pending_ws_id in ws_by_id:
            st.session_state["workspace_switcher_select"] = pending_ws_id
            current_ws_id = pending_ws_id
        elif (
            "workspace_switcher_select" not in st.session_state
            or st.session_state["workspace_switcher_select"] not in ws_by_id
        ):
            st.session_state["workspace_switcher_select"] = current_ws_id

        selected_ws_id = (
            st.selectbox(
                "Workspace",
                options=ws_ids,
                format_func=lambda wid: ws_by_id[wid].name,
                key="workspace_switcher_select",
            )
            or current_ws_id
        )
        if selected_ws_id not in ws_by_id:
            selected_ws_id = current_ws_id
        if selected_ws_id != current_ws_id:
            deps.switch_active_workspace(ws_by_id[selected_ws_id])
            st.rerun()

        active_workspace = ws_by_id.get(selected_ws_id) or ws_by_id[current_ws_id]

        with st.expander("Manage workspaces", expanded=False):
            new_ws_name = st.text_input(
                "New workspace name",
                placeholder="e.g., Roast Lab Cairo",
                key="new_workspace_name_input",
            )
            if st.button(
                "Create workspace",
                key="create_workspace_btn",
                width="stretch",
            ):
                clean_name = new_ws_name.strip()
                if clean_name:
                    valid_pack_ids = {p.id for p in list_register_packs()}
                    raw_pack_id = str(
                        st.session_state.get(
                            "register_pack_id", DEFAULT_REGISTER_PACK_ID
                        )
                        or ""
                    ).strip()
                    safe_pack_id = raw_pack_id if raw_pack_id in valid_pack_ids else ""
                    try:
                        created = create_workspace(
                            clean_name,
                            active_platforms=list(st.session_state.active_platforms),
                            default_persona=st.session_state.persona_id,
                            default_dialect=st.session_state.arabic_dialect,
                            default_register_pack=safe_pack_id,
                        )
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        deps.switch_active_workspace(created)
                        st.rerun()
                else:
                    st.warning("Enter a workspace name first.")

            if active_workspace.id != DEFAULT_WORKSPACE_ID:
                confirm_delete = st.checkbox(
                    f"Confirm deleting '{active_workspace.name}'",
                    key=f"confirm_delete_ws_{active_workspace.id}",
                )
                if st.button(
                    f"Delete '{active_workspace.name}'",
                    key="delete_active_workspace_btn",
                    width="stretch",
                    disabled=not confirm_delete,
                ):
                    delete_workspace(active_workspace.id)
                    fallback_ws = get_workspace(DEFAULT_WORKSPACE_ID) or list_workspaces()[0]
                    deps.switch_active_workspace(fallback_ws)
                    st.rerun()

        all_pids = list(PLATFORM_PROFILES.keys())
        new_active = list(st.session_state.active_platforms)
        if is_lab:
            new_active = st.multiselect(
                "My active platforms",
                options=all_pids,
                default=st.session_state.active_platforms,
                format_func=lambda pid: PLATFORM_PROFILES[pid].short_label,
                help="Show only the platforms you publish to.",
            )
            if not new_active:
                new_active = [st.session_state.platform_id]

        current_pid = st.session_state.platform_id
        if current_pid not in new_active:
            current_pid = new_active[0]

        new_platform_id = st.selectbox(
            "Anchor Platform",
            options=new_active,
            index=new_active.index(current_pid),
            format_func=lambda pid: PLATFORM_PROFILES[pid].name,
        )
        active_platform = get_platform_profile(new_platform_id)

        if new_platform_id != st.session_state.platform_id:
            resolved_pid = SessionStateManager.workspace().select_platform(
                new_platform_id, active_platforms=new_active
            )
            deps.persist_current_settings(
                platform_id=resolved_pid, active_platforms=st.session_state.active_platforms
            )
            SessionStateManager.reset_optimization_state()
            st.rerun()

        if active_platform.kind == "multi":
            st.session_state.thread_length = st.slider(
                f"Target {active_platform.item_label}s count",
                min_value=MIN_THREAD_LENGTH,
                max_value=MAX_THREAD_LENGTH,
                value=st.session_state.thread_length,
            )
            if active_platform.id == "x_thread":
                st.session_state.add_numbering = st.checkbox(
                    "Reserve space & add numbering (1/N)",
                    value=st.session_state.add_numbering,
                )

        persona_ids = list(PERSONA_PRESETS.keys())
        new_persona_id = (
            st.selectbox(
                "Voice & goal preset",
                options=persona_ids,
                index=persona_ids.index(st.session_state.persona_id)
                if st.session_state.persona_id in persona_ids
                else 0,
                format_func=lambda pid: PERSONA_PRESETS[pid].label,
            )
            or persona_ids[0]
        )

        lang_labels = list(LANGUAGE_OPTIONS.keys())
        lang_choice = (
            st.selectbox(
                "Output language",
                options=lang_labels,
                index=_safe_index(st.session_state.language, LANGUAGE_OPTIONS),
            )
            or lang_labels[0]
        )
        new_language = LANGUAGE_OPTIONS[lang_choice]

        new_dialect = st.session_state.arabic_dialect
        new_register_pack_id = str(
            st.session_state.get("register_pack_id", DEFAULT_REGISTER_PACK_ID) or ""
        )
        new_warmth_level = str(
            st.session_state.get("warmth_level", DEFAULT_WARMTH_LEVEL) or ""
        )
        if new_language in ("ar", "auto"):
            dialect_ids = list(ARABIC_DIALECT_PRESETS.keys())
            new_dialect = st.selectbox(
                "Arabic dialect",
                options=dialect_ids,
                index=dialect_ids.index(st.session_state.arabic_dialect)
                if st.session_state.arabic_dialect in dialect_ids
                else 0,
                format_func=lambda did: ARABIC_DIALECT_PRESETS[did].label,
                help="Applied whenever generating Arabic output.",
            )
            available_packs = list_register_packs()
            pack_map = {"": "None (Standard Dialect Only)"}
            for p in available_packs:
                pack_map[p.id] = p.name
            pack_ids = list(pack_map.keys())
            pending_pack = st.session_state.pop("_pending_register_pack_id", None)
            if pending_pack is not None:
                safe_pending = pending_pack if pending_pack in pack_ids else ""
                st.session_state.register_pack_id = safe_pending
                st.session_state.register_pack_select = safe_pending
                new_register_pack_id = safe_pending
            elif (
                "register_pack_select" in st.session_state
                and st.session_state["register_pack_select"] not in pack_ids
            ):
                st.session_state.register_pack_select = ""
                st.session_state.register_pack_id = ""
                new_register_pack_id = ""
            prev_pack_id = str(
                st.session_state.get("register_pack_id", DEFAULT_REGISTER_PACK_ID) or ""
            )
            new_register_pack_id = (
                st.selectbox(
                    "Arabic Register Pack",
                    options=pack_ids,
                    index=pack_ids.index(new_register_pack_id)
                    if new_register_pack_id in pack_ids
                    else 0,
                    format_func=lambda pid: pack_map[pid],
                    key="register_pack_select",
                    help="Pluggable Arabic voice pack (Seed Corpus + Preferred Glossary + Platform Tone Shift).",
                )
                or ""
            )
            warmth_options = ["", *WARMTH_LEVEL_ORDER]
            if new_register_pack_id != prev_pack_id and new_register_pack_id:
                # Reset stale Warmth Dial override back to pack default when switching packs
                st.session_state["warmth_register_dial_slider"] = ""
                new_warmth_level = ""
            safe_warmth = new_warmth_level if new_warmth_level in warmth_options else ""
            new_warmth_level = st.select_slider(
                "Warmth / Register Dial",
                options=warmth_options,
                value=safe_warmth,
                format_func=lambda wid: (
                    "Auto (Pack Default)"
                    if not wid
                    else WARMTH_LEVEL_PRESETS[wid].short_label
                ),
                key="warmth_register_dial_slider",
                help="Adjust reader distance across 4 levels: Formal Calm -> White Arabic -> Educated Colloquial -> Warm & Conversational.",
            )
            active_warmth_preset = get_warmth_preset(new_warmth_level)
            if active_warmth_preset is not None:
                st.caption(f"{active_warmth_preset.label} — {active_warmth_preset.description}")

        # Default technical values from session state (preserved cleanly in Creator Mode)
        free_only = bool(st.session_state.free_models_only)
        new_gen_model = st.session_state.selected_model
        new_eval_model = st.session_state.evaluator_model
        new_adapter = st.session_state.adapter
        new_strategy = st.session_state.optimization_strategy
        new_voice_strategy = st.session_state.get(
            "voice_strategy", DEFAULT_VOICE_STRATEGY
        )
        use_parallel = bool(st.session_state.use_parallel_angles)
        enable_streaming = bool(st.session_state.enable_streaming)
        use_compiled_voice = bool(st.session_state.use_compiled_voice)
        use_cache = bool(st.session_state.use_cache)
        iterations = int(st.session_state.iterations)
        patience = int(st.session_state.patience)

        profile_info = deps.cached_get_profile_info(
            active_platform.id, workspace_id=active_workspace.id
        )

        available_models: Dict[str, str] = {}
        pricing_map: Dict[str, ModelPricing] = {}

        if is_lab:
            st.divider()
            st.subheader("Engine & model settings")

            strategy_options = {
                "⚡ Pairwise 3-Angle (Fast & low token)": "pairwise",
                "🔬 Hill-Climbing Loop (Iterative)": "hill_climbing",
            }
            strategy_labels = list(strategy_options.keys())
            strategy_choice = (
                st.selectbox(
                    "Single-post engine",
                    options=strategy_labels,
                    index=_safe_index(st.session_state.optimization_strategy, strategy_options),
                )
                or strategy_labels[0]
            )
            new_strategy = strategy_options[strategy_choice]

            voice_labels = list(VOICE_STRATEGIES.keys())
            voice_choice = (
                st.selectbox(
                    "Voice learning strategy",
                    options=voice_labels,
                    index=_safe_index(new_voice_strategy, VOICE_STRATEGIES),
                    help="Dynamic Few-Shot retrieves top human-edited winners at $0 compile cost (default).",
                )
                or voice_labels[0]
            )
            new_voice_strategy = VOICE_STRATEGIES[voice_choice]

            filter_col, refresh_col = st.columns([3, 1])
            with filter_col:
                prev_free_only = bool(st.session_state.get("free_models_only", True))
                free_only = st.checkbox(
                    "Free models only",
                    value=prev_free_only,
                    key="free_models_only_checkbox",
                )
            with refresh_col:
                if st.button("🔄", help="Refresh OpenRouter models list"):
                    clear_fn = getattr(deps.cached_openrouter_catalog, "clear", None)
                    if callable(clear_fn):
                        clear_fn()
                    st.rerun()

            available_models, pricing_map = deps.fetch_catalog_and_pricing(
                free_only=free_only
            )
            if free_only == prev_free_only:
                for saved_id in (
                    st.session_state.selected_model,
                    st.session_state.evaluator_model,
                ):
                    if saved_id and saved_id not in available_models.values():
                        available_models[f"{saved_id} (saved)"] = saved_id

            st.caption(f"Loaded {len(available_models)} OpenRouter models.")

            model_names = list(available_models.keys())
            gen_name = (
                st.selectbox(
                    "Generator model",
                    options=model_names,
                    index=_safe_index(st.session_state.selected_model, available_models),
                )
                or model_names[0]
            )
            eval_name = (
                st.selectbox(
                    "Evaluator model (temp 0.0)",
                    options=model_names,
                    index=_safe_index(st.session_state.evaluator_model, available_models),
                )
                or model_names[0]
            )
            new_gen_model = available_models[gen_name]
            new_eval_model = available_models[eval_name]

            available_adapters = get_available_adapters()
            adapter_names = list(available_adapters.keys())
            adapter_label = (
                st.selectbox(
                    "DSPy adapter",
                    options=adapter_names,
                    index=_safe_index(st.session_state.adapter, available_adapters),
                )
                or adapter_names[0]
            )
            new_adapter = available_adapters[adapter_label]

            use_parallel = st.checkbox(
                "Parallel 3-Angle opening",
                value=bool(st.session_state.use_parallel_angles),
            )
            enable_streaming = st.checkbox(
                "Live streaming (dspy.streamify)",
                value=bool(st.session_state.enable_streaming),
            )
            use_compiled_voice = st.checkbox(
                "Use compiled voice profile (GEPA)",
                value=bool(st.session_state.use_compiled_voice),
                disabled=not profile_info.exists,
                help=(
                    f"Active profile: {Path(profile_info.path).name}"
                    if profile_info.exists
                    else f"Train a profile for {active_platform.short_label} in the Voice tab first."
                ),
            )
            if profile_info.exists and use_compiled_voice:
                st.caption(f"Using voice profile `{Path(profile_info.path).name}`")

            use_cache = st.checkbox("Enable DSPy cache", value=st.session_state.use_cache)

            if new_strategy == "hill_climbing" or active_platform.kind == "multi":
                st.divider()
                st.subheader("Iterative loop limits")
                iterations = int(
                    st.number_input(
                        "Max iterations",
                        min_value=1,
                        max_value=50,
                        value=int(st.session_state.iterations),
                    )
                )
                patience = int(
                    st.number_input(
                        "Patience (early stop)",
                        min_value=1,
                        max_value=25,
                        value=int(st.session_state.patience),
                    )
                )

            st.divider()
            render_category_management(
                active_platform, workspace_id=active_workspace.id
            )

            st.divider()
            with st.expander("Storage & JSON export", expanded=False):
                storage_info = get_storage_status()
                st.caption(
                    f"SQLite `{storage_info['db_filename']}` "
                    f"(journal: `{storage_info['journal_mode']}`)"
                )
                st.download_button(
                    "Export all data (JSON)",
                    data=export_database_json,
                    file_name="post_optimizer_backup.json",
                    mime="application/json",
                    key="export_db_json_sidebar_btn",
                    width="stretch",
                )
        else:
            # Creator Mode: still pull cached pricing map silently without rendering model controls
            available_models, pricing_map = deps.fetch_catalog_and_pricing(
                free_only=free_only
            )
            if profile_info.exists and use_compiled_voice:
                st.caption(f"Voice profile active: `{Path(profile_info.path).name}`")

        st.divider()
        lab_toggle = st.toggle(
            "⚙️ DSPy Lab Mode",
            value=is_lab,
            key="dspy_lab_mode_toggle",
            help="Show advanced model, adapter, rubric, and DSPy diagnostic controls.",
        )
        new_studio_mode = "lab" if lab_toggle else "creator"

        changed = (
            new_gen_model != st.session_state.selected_model
            or new_eval_model != st.session_state.evaluator_model
            or free_only != st.session_state.free_models_only
            or new_adapter != st.session_state.adapter
            or new_strategy != st.session_state.optimization_strategy
            or new_voice_strategy
            != st.session_state.get("voice_strategy", DEFAULT_VOICE_STRATEGY)
            or use_parallel != st.session_state.use_parallel_angles
            or enable_streaming != st.session_state.enable_streaming
            or use_compiled_voice != st.session_state.use_compiled_voice
            or use_cache != st.session_state.use_cache
            or iterations != st.session_state.iterations
            or patience != st.session_state.patience
            or new_platform_id != st.session_state.platform_id
            or new_active != st.session_state.active_platforms
            or new_persona_id != st.session_state.persona_id
            or new_language != st.session_state.language
            or new_dialect != st.session_state.arabic_dialect
            or new_register_pack_id
            != st.session_state.get("register_pack_id", DEFAULT_REGISTER_PACK_ID)
            or new_warmth_level
            != st.session_state.get("warmth_level", DEFAULT_WARMTH_LEVEL)
            or new_studio_mode != st.session_state.studio_mode
        )
        if changed:
            SessionStateManager.update(
                selected_model=new_gen_model,
                evaluator_model=new_eval_model,
                free_models_only=free_only,
                adapter=new_adapter,
                optimization_strategy=new_strategy,
                voice_strategy=new_voice_strategy,
                use_parallel_angles=use_parallel,
                enable_streaming=enable_streaming,
                use_compiled_voice=use_compiled_voice,
                use_cache=use_cache,
                iterations=iterations,
                patience=patience,
                platform_id=new_platform_id,
                active_platforms=new_active,
                persona_id=new_persona_id,
                language=new_language,
                arabic_dialect=new_dialect,
                register_pack_id=new_register_pack_id,
                warmth_level=new_warmth_level,
                studio_mode=new_studio_mode,
            )
            deps.persist_current_settings()
            if (
                new_active != active_workspace.active_platforms
                or new_persona_id != active_workspace.default_persona
                or new_dialect != active_workspace.default_dialect
                or new_register_pack_id != active_workspace.default_register_pack
            ):
                active_workspace = upsert_workspace(
                    active_workspace.model_copy(
                        update={
                            "active_platforms": list(new_active),
                            "default_persona": new_persona_id,
                            "default_dialect": new_dialect,
                            "default_register_pack": new_register_pack_id,
                        }
                    )
                )
            if new_studio_mode != ("lab" if is_lab else "creator"):
                st.rerun()

    return StudioRuntimeConfig(
        active_workspace=active_workspace,
        available_models=available_models,
        pricing_map=pricing_map,
        active_platform=active_platform,
        active_platforms=new_active,
        active_persona=get_persona_preset(new_persona_id),
        output_language=new_language,
        arabic_dialect=new_dialect,
        register_pack_id=new_register_pack_id,
        warmth_level=new_warmth_level,
        studio_mode=new_studio_mode,
        optimization_strategy=new_strategy,
        voice_strategy=new_voice_strategy,
        gen_model=new_gen_model,
        eval_model=new_eval_model,
        adapter_key=new_adapter,
        use_parallel=use_parallel,
        enable_streaming=enable_streaming,
        active_compiled_voice=use_compiled_voice and profile_info.exists,
        iterations=iterations,
        patience=patience,
    )
