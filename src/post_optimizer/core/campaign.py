"""
Multi-Angle Weekly Campaign Generator (Phase 3 / v11 — zero Streamlit dependency).
Transforms a single product sheet, technical note, or ingested source into 3–5 distinct
weekly publishing angles concurrently via dspy.Parallel:
- educational (تعليمي)
- customer_story (قصة عميل / إثبات)
- comparison (مقارنة)
- direct_offer (عرض مباشر)
- behind_the_scenes (كواليس البناء)
Enforces Fact Vault grounding, deterministic PostValidator hard gate (including banned_phrases),
and clean Markdown/JSON export.
"""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import dspy

from post_optimizer.constants import (
    CAMPAIGN_MAX_ANGLES,
    CAMPAIGN_MIN_ANGLES,
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_CAMPAIGN_ANGLE_IDS,
)
from post_optimizer.core.validators import PostValidator, repair_lm_context
from post_optimizer.helpers import (
    clean_tweet_text,
    collect_lm_history_usage,
    extract_prediction_usage,
    format_style_examples,
    format_thread_for_export,
    platform_effective_length,
    snapshot_lm_history,
    strip_leading_numbering,
)
from post_optimizer.models import (
    CampaignAnglePreset,
    CampaignPlan,
    CampaignPostItem,
    GlossaryEntry,
    ModelPricing,
    PersonaPreset,
    PlatformProfile,
    RegisterPack,
    TokenUsage,
    ValidationResult,
)
from post_optimizer.platforms import (
    build_platform_context_note,
    get_persona_preset,
    get_platform_profile,
)

CAMPAIGN_ANGLE_PRESETS: Dict[str, CampaignAnglePreset] = {
    "educational": CampaignAnglePreset(
        id="educational",
        label="📚 Educational / How-To",
        arabic_label="تعليمي / خطوات عملية",
        day_suggestion="Day 1 (Sun/Mon)",
        objective="Teach one crisp, save-worthy lesson or framework drawn directly from the source.",
        prompt_guidance=(
            "Angle: EDUCATIONAL / HOW-TO (تعليمي). Break down one concrete principle, mistake, "
            "or actionable checklist from the source so readers bookmark and share it. "
            "Lead with a practical insight, zero fluff, zero generic AI phrasing."
        ),
    ),
    "customer_story": CampaignAnglePreset(
        id="customer_story",
        label="💬 Customer Story / Proof",
        arabic_label="قصة عميل / إثبات واقعي",
        day_suggestion="Day 2 (Tue)",
        objective="Illustrate the real problem -> concrete outcome using grounded proof from the source.",
        prompt_guidance=(
            "Angle: CUSTOMER STORY / REAL PROOF (قصة عميل / إثبات). Highlight a relatable user "
            "pain point and show the tangible result strictly grounded in the source facts "
            "(NEVER invent fake names, testimonials, or unstated numbers—frame as a realistic "
            "scenario or cite only facts explicitly present in the brief/Fact Vault)."
        ),
    ),
    "comparison": CampaignAnglePreset(
        id="comparison",
        label="⚖️ Comparison / Before vs After",
        arabic_label="مقارنة / قبل وبعد",
        day_suggestion="Day 3 (Wed)",
        objective="Contrast the old painful approach against the better approach cleanly.",
        prompt_guidance=(
            "Angle: COMPARISON / BEFORE VS AFTER (مقارنة). Contrast the common painful status quo "
            "against the approach described in the brief with sharp, concrete trade-offs. "
            "Stay grounded in real differences without exaggerating."
        ),
    ),
    "direct_offer": CampaignAnglePreset(
        id="direct_offer",
        label="🎯 Direct Offer / CTA",
        arabic_label="عرض مباشر / دعوة واضحة",
        day_suggestion="Day 4 (Thu)",
        objective="Present the product, service, or resource clearly with a friction-free CTA.",
        prompt_guidance=(
            "Angle: DIRECT OFFER / CLEAR CTA (عرض مباشر). Clearly explain who this is for, "
            "the exact benefit/offer from the brief or Fact Vault, and end with one natural, "
            "clear next step (DM, comment keyword, link, or try it). Confident and warm, never spammy."
        ),
    ),
    "behind_the_scenes": CampaignAnglePreset(
        id="behind_the_scenes",
        label="🛠️ Behind the Scenes / Build Log",
        arabic_label="كواليس البناء / التجربة",
        day_suggestion="Day 5 (Fri/Sat)",
        objective="Share authentic builder/founder reasoning, trade-offs, or lessons learned.",
        prompt_guidance=(
            "Angle: BEHIND THE SCENES / BUILD LOG (كواليس البناء). Share the honest engineering "
            "or business decision behind the work—what broke, what was simplified, or why a "
            "specific trade-off was chosen. Authentic peer-to-peer tone."
        ),
    ),
}


def get_campaign_angle_preset(angle_id: str) -> CampaignAnglePreset:
    return CAMPAIGN_ANGLE_PRESETS.get(
        angle_id, CAMPAIGN_ANGLE_PRESETS["educational"]
    )


class CampaignSinglePostDraft(dspy.Signature):
    """Write ONE distinct, platform-native social post for a weekly multi-angle content campaign.
    Follow `angle_directive` closely so this post feels completely distinct from other days in the
    same week. Obey every platform constraint, language/dialect rule, persona, and Fact Vault rule
    in `platform_context`, NEVER contradict verified facts, NEVER use any banned phrase or AI slop,
    and stay strictly <= max_chars. Output ONLY the final post text."""

    source_brief: str = dspy.InputField(
        desc="Product sheet, technical note, or imported source brief"
    )
    angle_directive: str = dspy.InputField(
        desc="Specific campaign angle objective and writing instructions"
    )
    platform_context: str = dspy.InputField(
        desc="Target platform rules, fold limits, persona, language/dialect, and Fact Vault grounding"
    )
    style_examples: str = dspy.InputField(
        desc="Optional winning author voice examples"
    )
    max_chars: int = dspy.InputField(desc="Hard maximum effective character count")
    post_text: str = dspy.OutputField(
        desc="ONLY the final post text strictly <= max_chars, no quotes or preamble"
    )
    visual_suggestion: str = dspy.OutputField(
        desc="Concise 1-sentence visual/graphic idea for this post (empty string if text-only)"
    )


class CampaignMultiPartDraft(dspy.Signature):
    """Write ONE distinct multi-part social post (X Thread or Instagram Carousel) for a weekly
    multi-angle campaign. Follow `angle_directive` so this piece stands apart from other days.
    Produce exactly `target_parts` concise parts, each <= max_chars with NO numbering prefixes.
    Obey every platform rule, language/dialect, persona, and Fact Vault constraint."""

    source_brief: str = dspy.InputField(
        desc="Product sheet, technical note, or imported source brief"
    )
    angle_directive: str = dspy.InputField(
        desc="Specific campaign angle objective and writing instructions"
    )
    platform_context: str = dspy.InputField(
        desc="Target platform rules, persona, language/dialect, and Fact Vault grounding"
    )
    style_examples: str = dspy.InputField(
        desc="Optional winning author voice examples"
    )
    target_parts: int = dspy.InputField(desc="Exact number of tweets or slides")
    max_chars: int = dspy.InputField(
        desc="Hard maximum effective character count per part"
    )
    parts: List[str] = dspy.OutputField(
        desc="Ordered list of concise strings, each <= max_chars, no numbering prefix"
    )
    visual_suggestion: str = dspy.OutputField(
        desc="Concise 1-sentence visual/slide cover suggestion"
    )


class MultiAngleCampaignGeneratorModule(dspy.Module):
    """Generates 3–5 distinct weekly campaign posts concurrently with hard PostValidator gating."""

    def __init__(self, repair_attempts: int = 1) -> None:
        super().__init__()
        self.single_writer = dspy.ChainOfThought(CampaignSinglePostDraft)
        self.multi_writer = dspy.ChainOfThought(CampaignMultiPartDraft)
        self.repair_attempts = max(0, int(repair_attempts))
        self.last_usage: TokenUsage = TokenUsage()

    def _normalize_angle_ids(
        self, angle_ids: Optional[Sequence[str]]
    ) -> List[str]:
        if not angle_ids:
            return list(DEFAULT_CAMPAIGN_ANGLE_IDS)
        valid: List[str] = []
        for aid in angle_ids:
            if aid in CAMPAIGN_ANGLE_PRESETS and aid not in valid:
                valid.append(aid)
        if len(valid) < CAMPAIGN_MIN_ANGLES:
            for fallback in DEFAULT_CAMPAIGN_ANGLE_IDS:
                if fallback not in valid:
                    valid.append(fallback)
                if len(valid) >= CAMPAIGN_MIN_ANGLES:
                    break
        return valid[:CAMPAIGN_MAX_ANGLES]

    def forward(
        self,
        source_brief: str,
        platform: Optional[PlatformProfile] = None,
        persona: Optional[PersonaPreset] = None,
        angle_ids: Optional[Sequence[str]] = None,
        language: str = "auto",
        arabic_dialect: str = DEFAULT_ARABIC_DIALECT,
        style_examples: Optional[List[str]] = None,
        fact_vault_text: str = "",
        banned_phrases: Optional[Sequence[str]] = None,
        target_parts: int = 5,
        pricing_map: Optional[Dict[str, ModelPricing]] = None,
        register_pack: Optional[RegisterPack] = None,
        workspace_glossary: Optional[Sequence[GlossaryEntry]] = None,
        warmth_level: Optional[str] = None,
    ) -> CampaignPlan:
        self.last_usage = TokenUsage()
        brief = (source_brief or "").strip()
        if not brief:
            raise ValueError("Provide a product brief, note, or imported source first.")

        prof = platform or get_platform_profile("linkedin_post")
        active_persona = persona or get_persona_preset("tech_practitioner")
        chosen_ids = self._normalize_angle_ids(angle_ids)
        presets = [get_campaign_angle_preset(aid) for aid in chosen_ids]

        platform_ctx = build_platform_context_note(
            prof,
            active_persona,
            language=language,
            arabic_dialect=arabic_dialect,
            fact_vault_text=fact_vault_text,
            register_pack=register_pack,
            input_text=brief,
            workspace_glossary=workspace_glossary,
            warmth_level=warmth_level,
        )
        style_text = format_style_examples(style_examples)
        per_item_budget = (
            prof.max_chars - 7
            if prof.kind == "multi" and prof.id == "x_thread"
            else prof.max_chars
        )

        exec_pairs = []
        examples: List[dspy.Example] = []
        for preset in presets:
            if prof.kind == "multi":
                ex = dspy.Example(
                    source_brief=brief,
                    angle_directive=preset.prompt_guidance,
                    platform_context=platform_ctx,
                    style_examples=style_text,
                    target_parts=target_parts,
                    max_chars=per_item_budget,
                ).with_inputs(
                    "source_brief",
                    "angle_directive",
                    "platform_context",
                    "style_examples",
                    "target_parts",
                    "max_chars",
                )
                exec_pairs.append((self.multi_writer, ex))
            else:
                ex = dspy.Example(
                    source_brief=brief,
                    angle_directive=preset.prompt_guidance,
                    platform_context=platform_ctx,
                    style_examples=style_text,
                    max_chars=per_item_budget,
                ).with_inputs(
                    "source_brief",
                    "angle_directive",
                    "platform_context",
                    "style_examples",
                    "max_chars",
                )
                exec_pairs.append((self.single_writer, ex))
            examples.append(ex)

        active_lm = dspy.settings.lm
        snap = snapshot_lm_history(active_lm) if active_lm is not None else {}

        parallel = dspy.Parallel(
            num_threads=min(5, len(exec_pairs)),
            max_errors=len(exec_pairs),
            return_failed_examples=True,
            provide_traceback=False,
            disable_progress_bar=True,
        )
        raw_results, _failed_examples, exceptions = parallel(exec_pairs)
        exc_iter = iter(exceptions)

        posts: List[CampaignPostItem] = []

        for preset, ex, pred in zip(presets, examples, raw_results):
            if pred is None:
                exc = next(exc_iter, None)
                posts.append(
                    CampaignPostItem(
                        angle_id=preset.id,
                        angle_label=preset.label,
                        day_suggestion=preset.day_suggestion,
                        platform_id=prof.id,
                        kind=prof.kind,
                        content=[] if prof.kind == "multi" else "",
                        error=f"Generation failed: {exc}" if exc else "Generation failed.",
                    )
                )
                continue

            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            visual = str(getattr(pred, "visual_suggestion", "") or "").strip()

            if prof.kind == "multi":
                cleaned_parts = [
                    strip_leading_numbering(str(p))
                    for p in (getattr(pred, "parts", None) or [])
                    if str(p).strip()
                ]
                val = PostValidator.validate_multi(
                    cleaned_parts,
                    platform=prof,
                    expected_count=None,
                    custom_max_chars=per_item_budget,
                    banned_phrases=banned_phrases,
                    register_pack=register_pack,
                    warmth_level=warmth_level,
                    language=language,
                )
                if not val.is_valid and self.repair_attempts > 0:
                    repaired_parts, repaired_vis, repair_val = self._repair_multi(
                        ex=ex,
                        prof=prof,
                        per_item_budget=per_item_budget,
                        feedback=val.feedback_line(),
                        active_lm=active_lm,
                        banned_phrases=banned_phrases,
                        register_pack=register_pack,
                        warmth_level=warmth_level,
                        language=language,
                    )
                    if repair_val.is_valid:
                        cleaned_parts = repaired_parts
                        visual = repaired_vis or visual
                        val = repair_val

                if not val.is_valid:
                    posts.append(
                        CampaignPostItem(
                            angle_id=preset.id,
                            angle_label=preset.label,
                            day_suggestion=preset.day_suggestion,
                            platform_id=prof.id,
                            kind="multi",
                            content=[],
                            visual_suggestion=visual,
                            error=f"Constraint validation failed: {val.feedback_line()}",
                        )
                    )
                    continue

                posts.append(
                    CampaignPostItem(
                        angle_id=preset.id,
                        angle_label=preset.label,
                        day_suggestion=preset.day_suggestion,
                        platform_id=prof.id,
                        kind="multi",
                        content=cleaned_parts,
                        hook_preview=cleaned_parts[0][:140] if cleaned_parts else "",
                        char_info=f"{len(cleaned_parts)} {prof.item_label.lower()}s",
                        visual_suggestion=visual,
                    )
                )
            else:
                text = clean_tweet_text(str(getattr(pred, "post_text", "")))
                val = PostValidator.validate_single(
                    text,
                    platform=prof,
                    custom_max_chars=per_item_budget,
                    banned_phrases=banned_phrases,
                    register_pack=register_pack,
                    warmth_level=warmth_level,
                    language=language,
                )
                if not val.is_valid and self.repair_attempts > 0:
                    repaired_txt, repaired_vis, repair_val = self._repair_single(
                        ex=ex,
                        prof=prof,
                        per_item_budget=per_item_budget,
                        feedback=val.feedback_line(),
                        active_lm=active_lm,
                        banned_phrases=banned_phrases,
                        register_pack=register_pack,
                        warmth_level=warmth_level,
                        language=language,
                    )
                    if repair_val.is_valid:
                        text = repaired_txt
                        visual = repaired_vis or visual
                        val = repair_val

                if not val.is_valid:
                    posts.append(
                        CampaignPostItem(
                            angle_id=preset.id,
                            angle_label=preset.label,
                            day_suggestion=preset.day_suggestion,
                            platform_id=prof.id,
                            kind="single",
                            content="",
                            visual_suggestion=visual,
                            error=f"Constraint validation failed: {val.feedback_line()}",
                        )
                    )
                    continue

                eff = platform_effective_length(text, prof)
                first_line = text.splitlines()[0].strip() if text.splitlines() else text
                posts.append(
                    CampaignPostItem(
                        angle_id=preset.id,
                        angle_label=preset.label,
                        day_suggestion=preset.day_suggestion,
                        platform_id=prof.id,
                        kind="single",
                        content=text,
                        hook_preview=first_line[:140],
                        char_info=f"{eff}/{prof.max_chars} chars",
                        visual_suggestion=visual,
                    )
                )

        final_usage = (
            collect_lm_history_usage(
                snap,
                active_lm,
                fallback_usage=self.last_usage,
                pricing_map=pricing_map,
            )
            if active_lm is not None
            else self.last_usage
        )
        self.last_usage = final_usage

        return CampaignPlan(
            source_brief=brief,
            platform_id=prof.id,
            language=language,
            arabic_dialect=arabic_dialect,
            posts=posts,
            usage=final_usage,
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    def _repair_single(
        self,
        ex: dspy.Example,
        prof: PlatformProfile,
        per_item_budget: int,
        feedback: str,
        active_lm: Any,
        banned_phrases: Optional[Sequence[str]] = None,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Tuple[str, str, ValidationResult]:
        kwargs = dict(ex.inputs())
        kwargs["platform_context"] = (
            f"{kwargs['platform_context']}\nCRITICAL REPAIR REQUIREMENT: {feedback}"
        )
        try:
            if active_lm is not None:
                with repair_lm_context(active_lm, 1):
                    pred = self.single_writer(**kwargs)
            else:
                pred = self.single_writer(**kwargs)
            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            text = clean_tweet_text(str(getattr(pred, "post_text", "")))
            visual = str(getattr(pred, "visual_suggestion", "") or "").strip()
            return (
                text,
                visual,
                PostValidator.validate_single(
                    text,
                    platform=prof,
                    custom_max_chars=per_item_budget,
                    banned_phrases=banned_phrases,
                    register_pack=register_pack,
                    warmth_level=warmth_level,
                    language=language,
                ),
            )
        except Exception as exc:
            return (
                "",
                "",
                ValidationResult(
                    is_valid=False,
                    max_chars=per_item_budget,
                    errors=[f"Repair failed: {exc}"],
                ),
            )

    def _repair_multi(
        self,
        ex: dspy.Example,
        prof: PlatformProfile,
        per_item_budget: int,
        feedback: str,
        active_lm: Any,
        banned_phrases: Optional[Sequence[str]] = None,
        register_pack: Optional[RegisterPack] = None,
        warmth_level: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Tuple[List[str], str, ValidationResult]:
        kwargs = dict(ex.inputs())
        kwargs["platform_context"] = (
            f"{kwargs['platform_context']}\nCRITICAL REPAIR REQUIREMENT: {feedback}"
        )
        try:
            if active_lm is not None:
                with repair_lm_context(active_lm, 1):
                    pred = self.multi_writer(**kwargs)
            else:
                pred = self.multi_writer(**kwargs)
            self.last_usage = self.last_usage + extract_prediction_usage(pred)
            parts = [
                strip_leading_numbering(str(p))
                for p in (getattr(pred, "parts", None) or [])
                if str(p).strip()
            ]
            visual = str(getattr(pred, "visual_suggestion", "") or "").strip()
            return (
                parts,
                visual,
                PostValidator.validate_multi(
                    parts,
                    platform=prof,
                    expected_count=None,
                    custom_max_chars=per_item_budget,
                    banned_phrases=banned_phrases,
                    register_pack=register_pack,
                    warmth_level=warmth_level,
                    language=language,
                ),
            )
        except Exception as exc:
            return (
                [],
                "",
                ValidationResult(
                    is_valid=False,
                    max_chars=per_item_budget,
                    errors=[f"Repair failed: {exc}"],
                ),
            )


def export_campaign_markdown(plan: CampaignPlan) -> str:
    """Export a weekly Multi-Angle Campaign plan as clean Markdown (Obsidian-friendly)."""
    prof = get_platform_profile(plan.platform_id)
    lines: List[str] = [
        f"# Weekly Multi-Angle Campaign — {prof.name}",
        "",
        f"- **Generated:** {plan.created_at or 'N/A'}",
        f"- **Platform:** {prof.name}",
        f"- **Posts:** {len(plan.posts)}",
        "",
        "## Source Brief",
        "",
        plan.source_brief,
        "",
    ]

    for idx, item in enumerate(plan.posts, start=1):
        lines.append("---")
        lines.append("")
        lines.append(
            f"## {idx}. {item.day_suggestion} — {item.angle_label}"
            + (f" ({item.char_info})" if item.char_info else "")
        )
        lines.append("")
        if item.error:
            lines.append(f"> Error: {item.error}")
            lines.append("")
            continue

        if item.kind == "multi" and isinstance(item.content, list):
            item_prefix = "Slide" if prof.id == "instagram_carousel" else ""
            lines.append(
                format_thread_for_export(
                    item.content, add_numbering=True, item_label=item_prefix
                )
            )
        else:
            lines.append(str(item.content))
        lines.append("")
        if item.visual_suggestion:
            lines.append(f"**Visual direction:** {item.visual_suggestion}")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def export_campaign_json(plan: CampaignPlan) -> str:
    """Export a weekly Multi-Angle Campaign plan as formatted UTF-8 JSON."""
    return json.dumps(plan.model_dump(), indent=2, ensure_ascii=False)
