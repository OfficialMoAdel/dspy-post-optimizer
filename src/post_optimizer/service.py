"""
Headless Pure-Python Service Facade (zero Streamlit dependency).
Provides backwards-compatible JSON-serializable `*_payload` entry points for CLI, MCP,
and scripts by delegating to capability-focused modules under `post_optimizer.services`,
while explicitly forwarding module-level test monkeypatch seams (`ENV_FILE`, `INGEST_MAX_BYTES`,
`create_isolated_lm`, `create_evaluator_lm`, `CascadeRepurposerModule`,
`MultiAngleCampaignGeneratorModule`, and `socket`).
"""

import socket  # noqa: F401 - compatibility seam for tests monkeypatching service.socket
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import dspy

from post_optimizer.constants import (
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_PERSONA_ID,
    DEFAULT_PLATFORM_ID,
    DEFAULT_REGISTER_PACK_ID,
    DEFAULT_WORKSPACE_ID,
    ENV_FILE,
    INGEST_MAX_BYTES,
)
from post_optimizer.core.campaign import MultiAngleCampaignGeneratorModule
from post_optimizer.core.cascade import CascadeRepurposerModule
from post_optimizer.core.pack_extractor import PersonalDialectExtractorModule
from post_optimizer.lm_factory import create_evaluator_lm, create_isolated_lm
from post_optimizer.services.diagnostics import run_doctor
from post_optimizer.services.generation import (
    CampaignRequest,
    CascadeRequest,
    GenerationRequest,
    build_debug_context,
    cascade_repurpose,
    generate_campaign,
    generate_post,
)
from post_optimizer.services.ingest_service import ingest_source
from post_optimizer.services.packs import (
    delete_custom_pack,
    extract_personal_pack_service,
    list_register_packs_summary,
)
from post_optimizer.services.runs import export_all_json
from post_optimizer.services.validation import validate_post
from post_optimizer.services.voice import prepare_style_and_voice
from post_optimizer.services.workspaces import (
    add_fact,
    add_glossary_entry,
    create_workspace,
    delete_glossary_entry,
    get_fact_vault,
    get_glossary,
    list_workspaces,
    resolve_runtime_defaults,
    resolve_workspace,
)

# Internal delegation aliases (note: `_resolve_runtime_defaults` and `_prepare_style_and_voice` use keyword-only parameters)
_resolve_workspace = resolve_workspace
_resolve_runtime_defaults = resolve_runtime_defaults
_build_debug_context = build_debug_context
_prepare_style_and_voice = prepare_style_and_voice


def list_register_packs_payload(custom_dir: Optional[str] = None) -> Dict[str, Any]:
    return list_register_packs_summary(custom_dir=custom_dir)


def extract_personal_pack_payload(
    pack_name: str,
    samples_text: Optional[str] = None,
    samples: Optional[Sequence[str]] = None,
    file_path: Optional[str] = None,
    pack_id: Optional[str] = None,
    default_platform_id: Optional[str] = None,
    use_ai: bool = False,
    bind_workspace: bool = False,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    lm: Optional[dspy.LM] = None,
    custom_dir: Optional[str] = None,
    extractor_module: Optional[PersonalDialectExtractorModule] = None,
) -> Dict[str, Any]:
    """Extract a Personal Dialect Pack from 3–10 user sample posts and save it to `data/register_packs/`."""
    result = extract_personal_pack_service(
        pack_name=pack_name,
        samples_text=samples_text,
        samples=samples,
        file_path=file_path,
        pack_id=pack_id,
        default_platform_id=default_platform_id,
        use_ai=use_ai,
        bind_workspace=bind_workspace,
        workspace_id=workspace_id,
        model=model,
        adapter_key=adapter_key,
        lm=lm,
        custom_dir=custom_dir,
        extractor_module=extractor_module,
        max_file_bytes=INGEST_MAX_BYTES,
        lm_factory=create_isolated_lm,
    )
    return result.model_dump()


def delete_custom_pack_payload(
    pack_id: str,
    custom_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete a user-created custom Register Pack JSON (bundled packs remain untouched)."""
    deleted = delete_custom_pack(pack_id, custom_dir=custom_dir)
    return {"id": pack_id, "deleted": deleted}


def get_glossary_payload(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    register_pack_id: Optional[str] = None,
    query_text: Optional[str] = None,
) -> Dict[str, Any]:
    return get_glossary(
        workspace_id=workspace_id,
        register_pack_id=register_pack_id,
        query_text=query_text,
    )


def add_glossary_entry_payload(
    source: str,
    target: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    variants: Optional[Sequence[str]] = None,
    kind: Optional[str] = None,
    priority: Optional[int] = None,
) -> Dict[str, Any]:
    saved = add_glossary_entry(
        source=source,
        target=target,
        workspace_id=workspace_id,
        variants=variants,
        kind=kind,
        priority=priority,
    )
    return saved.model_dump()


def delete_glossary_entry_payload(entry_id: int) -> Dict[str, Any]:
    deleted = delete_glossary_entry(int(entry_id))
    return {"id": int(entry_id), "deleted": deleted}


def list_workspaces_payload() -> Dict[str, Any]:
    workspaces = list_workspaces()
    return {
        "count": len(workspaces),
        "workspaces": [w.model_dump() for w in workspaces],
    }


def create_workspace_payload(
    name: str,
    active_platforms: Optional[Sequence[str]] = None,
    default_persona: str = DEFAULT_PERSONA_ID,
    default_dialect: str = DEFAULT_ARABIC_DIALECT,
    default_register_pack: str = DEFAULT_REGISTER_PACK_ID,
) -> Dict[str, Any]:
    created = create_workspace(
        name=name,
        active_platforms=active_platforms,
        default_persona=default_persona,
        default_dialect=default_dialect,
        default_register_pack=default_register_pack,
    )
    return created.model_dump()


def get_fact_vault_payload(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> Dict[str, Any]:
    return get_fact_vault(workspace_id=workspace_id)


def add_fact_payload(
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    category: str = "Product & Features",
    content: str = "",
    banned_phrases: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    saved = add_fact(
        workspace_id=workspace_id,
        category=category,
        content=content,
        banned_phrases=banned_phrases,
    )
    return saved.model_dump()


def doctor_payload(
    live_check: bool = False,
    model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    check_network: bool = True,
    live_lm: Optional[dspy.LM] = None,
) -> Dict[str, Any]:
    """Isolated environment & runtime diagnostics."""
    report = run_doctor(
        live_check=live_check,
        model=model,
        adapter_key=adapter_key,
        check_network=check_network,
        live_lm=live_lm,
        env_file=ENV_FILE,
        lm_factory=create_isolated_lm,
    )
    return report.model_dump()


def validate_post_payload(
    content: Union[str, Sequence[str]],
    platform_id: str = DEFAULT_PLATFORM_ID,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    extra_banned_phrases: Optional[Sequence[str]] = None,
    register_pack_id: Optional[str] = None,
    warmth_level: Optional[str] = None,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic platform constraint + Fact Vault banned_phrases + Hybrid Drift Gate + AI-slop checker ($0)."""
    outcome = validate_post(
        content=content,
        platform_id=platform_id,
        workspace_id=workspace_id,
        extra_banned_phrases=extra_banned_phrases,
        register_pack_id=register_pack_id,
        warmth_level=warmth_level,
        language=language,
    )
    return outcome.model_dump()


def ingest_source_payload(
    url: Optional[str] = None,
    file_path: Optional[str] = None,
    markdown_text: Optional[str] = None,
    filename: str = "note.md",
    save_to_vault: bool = False,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    enrich_with_ai: bool = False,
    model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    http_get: Optional[Callable[..., Any]] = None,
    resolver: Optional[Callable[..., Any]] = None,
    lm: Optional[dspy.LM] = None,
) -> Dict[str, Any]:
    """Ingest a URL, local file (.md/.txt/.pdf), or raw Obsidian/Markdown text and optionally save facts."""
    result, ws_id, saved_count = ingest_source(
        url=url,
        file_path=file_path,
        markdown_text=markdown_text,
        filename=filename,
        save_to_vault=save_to_vault,
        workspace_id=workspace_id,
        enrich_with_ai=enrich_with_ai,
        model=model,
        adapter_key=adapter_key,
        http_get=http_get,
        resolver=resolver,
        lm=lm,
        max_file_bytes=INGEST_MAX_BYTES,
        lm_factory=create_isolated_lm,
    )
    payload = result.model_dump()
    payload["workspace_id"] = ws_id
    payload["saved_to_vault_count"] = saved_count
    return payload


def generate_post_payload(
    input_text: str,
    platform_id: Optional[str] = None,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    persona_id: Optional[str] = None,
    language: Optional[str] = None,
    arabic_dialect: Optional[str] = None,
    register_pack_id: Optional[str] = None,
    warmth_level: Optional[str] = None,
    strategy: str = "pairwise",
    voice_strategy: Optional[str] = None,
    polish_draft: bool = False,
    target_parts: int = 5,
    iterations: int = 3,
    patience: int = 2,
    model: Optional[str] = None,
    evaluator_model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    style_examples: Optional[Sequence[str]] = None,
    save_run: bool = True,
    generator_lm: Optional[dspy.LM] = None,
    evaluator_lm: Optional[dspy.LM] = None,
    optimizer_override: Optional[Any] = None,
    include_debug: bool = False,
) -> Dict[str, Any]:
    """Generate/optimize a platform-native post headlessly with Workspace Fact Vault, Register Pack & Voice."""
    resp = generate_post(
        GenerationRequest(
            input_text=input_text,
            platform_id=platform_id,
            workspace_id=workspace_id,
            persona_id=persona_id,
            language=language,
            arabic_dialect=arabic_dialect,
            register_pack_id=register_pack_id,
            warmth_level=warmth_level,
            strategy=strategy,
            voice_strategy=voice_strategy,
            polish_draft=polish_draft,
            target_parts=target_parts,
            iterations=iterations,
            patience=patience,
            model=model,
            evaluator_model=evaluator_model,
            adapter_key=adapter_key,
            style_examples=style_examples,
            save_run=save_run,
            generator_lm=generator_lm,
            evaluator_lm=evaluator_lm,
            optimizer_override=optimizer_override,
            include_debug=include_debug,
        ),
        lm_factory=create_isolated_lm,
        eval_lm_factory=create_evaluator_lm,
    )
    payload = resp.model_dump()
    if not include_debug:
        payload.pop("debug_context", None)
    return payload


def generate_campaign_payload(
    source_brief: str,
    platform_id: Optional[str] = None,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    angle_ids: Optional[Sequence[str]] = None,
    persona_id: Optional[str] = None,
    language: Optional[str] = None,
    arabic_dialect: Optional[str] = None,
    register_pack_id: Optional[str] = None,
    warmth_level: Optional[str] = None,
    voice_strategy: Optional[str] = None,
    target_parts: int = 5,
    model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    generator_lm: Optional[dspy.LM] = None,
    campaign_module: Optional[MultiAngleCampaignGeneratorModule] = None,
    include_debug: bool = False,
) -> Dict[str, Any]:
    """Generate a 3–5 angle weekly campaign headlessly and return structured JSON + Markdown."""
    resp = generate_campaign(
        CampaignRequest(
            source_brief=source_brief,
            platform_id=platform_id,
            workspace_id=workspace_id,
            angle_ids=angle_ids,
            persona_id=persona_id,
            language=language,
            arabic_dialect=arabic_dialect,
            register_pack_id=register_pack_id,
            warmth_level=warmth_level,
            voice_strategy=voice_strategy,
            target_parts=target_parts,
            model=model,
            adapter_key=adapter_key,
            generator_lm=generator_lm,
            campaign_module=campaign_module,
            include_debug=include_debug,
        ),
        lm_factory=create_isolated_lm,
        campaign_module_cls=MultiAngleCampaignGeneratorModule,
    )
    payload = resp.plan.model_dump()
    payload["workspace_id"] = resp.workspace_id
    payload["register_pack_id"] = resp.register_pack_id
    payload["warmth_level"] = resp.warmth_level
    payload["markdown"] = resp.markdown
    if include_debug and resp.debug_context is not None:
        payload["debug_context"] = resp.debug_context
    return payload


def cascade_repurpose_payload(
    anchor_content: Union[str, List[str]],
    source_platform_id: str,
    target_platform_ids: Sequence[str],
    original_concept: str = "",
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    persona_id: Optional[str] = None,
    language: Optional[str] = None,
    arabic_dialect: Optional[str] = None,
    register_pack_id: Optional[str] = None,
    warmth_level: Optional[str] = None,
    voice_strategy: Optional[str] = None,
    target_parts: int = 5,
    model: Optional[str] = None,
    adapter_key: Optional[str] = None,
    generator_lm: Optional[dspy.LM] = None,
    repurposer_module: Optional[CascadeRepurposerModule] = None,
    include_debug: bool = False,
) -> Dict[str, Any]:
    """Repurpose an Anchor post into multiple target platforms concurrently with Fact Vault & Register Pack gating."""
    resp = cascade_repurpose(
        CascadeRequest(
            anchor_content=anchor_content,
            source_platform_id=source_platform_id,
            target_platform_ids=target_platform_ids,
            original_concept=original_concept,
            workspace_id=workspace_id,
            persona_id=persona_id,
            language=language,
            arabic_dialect=arabic_dialect,
            register_pack_id=register_pack_id,
            warmth_level=warmth_level,
            voice_strategy=voice_strategy,
            target_parts=target_parts,
            model=model,
            adapter_key=adapter_key,
            generator_lm=generator_lm,
            repurposer_module=repurposer_module,
            include_debug=include_debug,
        ),
        lm_factory=create_isolated_lm,
        repurposer_module_cls=CascadeRepurposerModule,
    )
    result_payload: Dict[str, Any] = {
        "workspace_id": resp.workspace_id,
        "source_platform_id": resp.source_platform_id,
        "register_pack_id": resp.register_pack_id,
        "warmth_level": resp.warmth_level,
        "drafts": [d.model_dump() for d in resp.drafts],
        "usage": resp.usage.model_dump(),
    }
    if include_debug and resp.debug_context is not None:
        result_payload["debug_context"] = resp.debug_context
    return result_payload


def export_all_payload() -> str:
    return export_all_json()
