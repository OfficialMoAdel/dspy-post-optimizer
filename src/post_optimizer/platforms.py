"""
Platform profiles, Voice/Goal persona presets, and platform-specific prompt helpers (v8).
Designed to serve both technical creators (X/LinkedIn) and businesses/brands (Facebook/Instagram)
in both English and Arabic.
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from post_optimizer.constants import (
    DEFAULT_ARABIC_DIALECT,
    DEFAULT_PERSONA_ID,
    DEFAULT_PLATFORM_ID,
)
from post_optimizer.models import (
    CategoryConfig,
    DialectPreset,
    PersonaPreset,
    PlatformProfile,
    RegisterPack,
    SteeringPreset,
    WarmthPreset,
)


def _cats(raw: List[Dict[str, Any]]) -> List[CategoryConfig]:
    return [CategoryConfig(**item) for item in raw]


PLATFORM_PROFILES: Dict[str, PlatformProfile] = {
    "x_single": PlatformProfile(
        id="x_single",
        name="X (Twitter) — Single Post",
        short_label="🐦 X Single",
        icon="🐦",
        kind="single",
        item_label="Tweet",
        max_chars=280,
        ideal_min_chars=100,
        ideal_max_chars=260,
        hook_fold_chars=None,
        counts_urls_as_23=True,
        formatting_rules=(
            "Write a single punchy X post strictly <= 280 characters (URLs count as 23 chars). "
            "Use short scannable lines with clean spacing, a sharp opening hook, and zero fluff or hashtags unless essential."
        ),
        default_categories=_cats(
            [
                {
                    "name": "Engagement Potential",
                    "description": "How likely users are to like, bookmark, repost, or reply",
                    "weight": 1.5,
                },
                {
                    "name": "Clarity & Readability",
                    "description": "How crisp, scannable, and easy to understand the post is",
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
        ),
    ),
    "x_thread": PlatformProfile(
        id="x_thread",
        name="X (Twitter) — Surgical Thread",
        short_label="🧵 X Thread",
        icon="🧵",
        kind="multi",
        item_label="Tweet",
        max_chars=280,
        ideal_min_chars=120,
        ideal_max_chars=260,
        hook_fold_chars=None,
        counts_urls_as_23=True,
        default_parts=5,
        formatting_rules=(
            "Write a cohesive X thread where Tweet 1 is an irresistible hook, each middle tweet covers ONE focused idea "
            "with an open loop pulling into the next tweet, and the last tweet delivers the payoff."
        ),
        default_categories=_cats(
            [
                {
                    "name": "Hook Strength",
                    "description": "First item creates a clear curiosity gap or promise that compels reading",
                    "weight": 2.0,
                },
                {
                    "name": "Flow & Transitions",
                    "description": "Each part naturally leads into the next with open loops and zero abrupt jumps",
                    "weight": 1.5,
                },
                {
                    "name": "Pacing & Density",
                    "description": "One focused idea per part with no filler or AI clichés",
                    "weight": 1.0,
                },
                {
                    "name": "Payoff & Clarity",
                    "description": "Final part delivers on the hook's promise with a clear takeaway",
                    "weight": 1.0,
                },
            ]
        ),
    ),
    "linkedin_post": PlatformProfile(
        id="linkedin_post",
        name="LinkedIn — Post",
        short_label="💼 LinkedIn",
        icon="💼",
        kind="single",
        item_label="LinkedIn Post",
        max_chars=3000,
        ideal_min_chars=600,
        ideal_max_chars=1500,
        hook_fold_chars=210,
        counts_urls_as_23=False,
        formatting_rules=(
            "Write a high-retention LinkedIn post (ideal 600–1,400 chars, hard max 3,000). "
            "CRITICAL: The first 1–2 lines MUST be <= 210 characters to hook readers BEFORE the '...see more' fold. "
            "Follow with short 1–3 sentence paragraphs, concrete takeaways or bullet points, and end with a genuine discussion question. "
            "Avoid cringe corporate buzzwords and excessive hashtags (max 3 relevant hashtags at the very end, or none)."
        ),
        default_categories=_cats(
            [
                {
                    "name": "Above-the-Fold Hook (First 210 chars)",
                    "description": "Opening 1–2 lines stop the scroll and earn the '...see more' click",
                    "weight": 2.0,
                },
                {
                    "name": "Structure & Scannability",
                    "description": "Short paragraphs, crisp rhythm, easy to skim on mobile without walls of text",
                    "weight": 1.3,
                },
                {
                    "name": "Human Voice & Credibility",
                    "description": "Sounds grounded and experienced, zero corporate clichés or robotic AI hype",
                    "weight": 1.4,
                },
                {
                    "name": "Value & Discussion Pull",
                    "description": "Delivers a concrete lesson and invites meaningful comments",
                    "weight": 1.2,
                },
            ]
        ),
    ),
    "instagram_post": PlatformProfile(
        id="instagram_post",
        name="Instagram — Post & Caption",
        short_label="📸 IG Post",
        icon="📸",
        kind="single",
        item_label="Instagram Caption",
        max_chars=2200,
        ideal_min_chars=150,
        ideal_max_chars=800,
        hook_fold_chars=125,
        counts_urls_as_23=False,
        formatting_rules=(
            "Write an engaging Instagram caption (ideal 150–700 chars, hard max 2,200). "
            "CRITICAL: The opening line MUST be <= 125 characters so it hooks before '...more'. "
            "Write to complement a visual (don't over-explain what an image already shows), keep paragraphs airy, "
            "include a clear save/share/DM call-to-action, and keep hashtags minimal (3–5 focused tags at the bottom)."
        ),
        default_categories=_cats(
            [
                {
                    "name": "First-Line Hook (<=125 chars)",
                    "description": "Grabs attention before the Instagram '...more' cutoff",
                    "weight": 1.8,
                },
                {
                    "name": "Save & Share Appeal",
                    "description": "Memorable, relatable, or actionable enough that readers save or send it",
                    "weight": 1.5,
                },
                {
                    "name": "Visual Synergy & Flow",
                    "description": "Natural mobile pacing that pairs cleanly with an image or reel",
                    "weight": 1.1,
                },
                {
                    "name": "Authentic Voice & CTA",
                    "description": "Warm, human tone with a natural, non-spammy call-to-action",
                    "weight": 1.2,
                },
            ]
        ),
    ),
    "instagram_carousel": PlatformProfile(
        id="instagram_carousel",
        name="Instagram — Carousel Slides",
        short_label="🎠 IG Carousel",
        icon="🎠",
        kind="multi",
        item_label="Slide",
        max_chars=220,
        ideal_min_chars=50,
        ideal_max_chars=180,
        hook_fold_chars=None,
        counts_urls_as_23=False,
        default_parts=5,
        formatting_rules=(
            "Write text for an Instagram Carousel deck (each slide strictly <= 220 chars so it stays readable on a graphic). "
            "Slide 1 = punchy cover headline that makes people swipe. "
            "Middle slides = 1 short bold headline + 1–2 crisp lines per slide. "
            "Final slide = clear summary + save/follow/DM CTA."
        ),
        default_categories=_cats(
            [
                {
                    "name": "Cover Slide Swipe Pull",
                    "description": "Slide 1 headline is short, bold, and makes the viewer swipe immediately",
                    "weight": 2.0,
                },
                {
                    "name": "Slide-to-Slide Momentum",
                    "description": "Logical progression where each slide builds curiosity for the next",
                    "weight": 1.5,
                },
                {
                    "name": "Visual Readability & Brevity",
                    "description": "Ultra-concise text per slide that fits cleanly on a visual card without crowding",
                    "weight": 1.4,
                },
                {
                    "name": "Closing Payoff & CTA",
                    "description": "Final slide rewards the swipe and gives a clear next action (Save/Share/DM)",
                    "weight": 1.1,
                },
            ]
        ),
    ),
    "facebook_post": PlatformProfile(
        id="facebook_post",
        name="Facebook — Post",
        short_label="📘 Facebook",
        icon="📘",
        kind="single",
        item_label="Facebook Post",
        max_chars=3000,
        ideal_min_chars=200,
        ideal_max_chars=1100,
        hook_fold_chars=240,
        counts_urls_as_23=False,
        formatting_rules=(
            "Write a natural, conversational Facebook post (ideal 250–1,000 chars). "
            "Open with a relatable hook or story line, write like you're talking to friends, customers, or a community group "
            "(not stiff corporate jargon), use clean paragraph breaks, and end with an easy-to-answer question or clear next step."
        ),
        default_categories=_cats(
            [
                {
                    "name": "Relatable Opening Hook",
                    "description": "Starts with a warm, human, or curiosity-sparking line that stops scrolling",
                    "weight": 1.6,
                },
                {
                    "name": "Conversational Warmth",
                    "description": "Feels natural and community-friendly rather than stiff or AI-generated",
                    "weight": 1.5,
                },
                {
                    "name": "Clarity & Easy Reading",
                    "description": "Short paragraphs and clear point that anyone in the target audience gets instantly",
                    "weight": 1.2,
                },
                {
                    "name": "Comments & Share Trigger",
                    "description": "Encourages replies, tags, or shares naturally",
                    "weight": 1.3,
                },
            ]
        ),
    ),
}


PERSONA_PRESETS: Dict[str, PersonaPreset] = {
    "tech_practitioner": PersonaPreset(
        id="tech_practitioner",
        label="⚙️ Tech / Practitioner",
        description="Direct, sharp, peer-to-peer engineering voice with zero hype.",
        voice_guidance=(
            "Write like a practicing engineer/builder sharing real operational lessons with peers. "
            "Be blunt, specific, and grounded; avoid buzzwords, exclamation overload, and corporate fluff."
        ),
        cta_style="End with a sharp takeaway rule or a thoughtful peer-level question.",
    ),
    "business_sales": PersonaPreset(
        id="business_sales",
        label="🛍️ Business / Brand & Offers",
        description="Warm, customer-focused, benefit-driven voice with clear CTA.",
        voice_guidance=(
            "Write like a trusted brand or business owner speaking directly to customers. "
            "Highlight clear benefits, solve a real customer pain point, stay warm and trustworthy (not pushy or spammy)."
        ),
        cta_style="End with a clear, friendly call-to-action (DM us, comment to get details, visit link, or save for later).",
    ),
    "educator_creator": PersonaPreset(
        id="educator_creator",
        label="🎓 Educator / Content Creator",
        description="Clear, structured, save-worthy teaching style for broad audiences.",
        voice_guidance=(
            "Write like an engaging educator who breaks complex ideas into simple, memorable steps. "
            "Prioritize clarity, relatable examples, and bookmark/save value."
        ),
        cta_style="End with a crisp summary takeaway and invite readers to save or share their experience.",
    ),
    "custom": PersonaPreset(
        id="custom",
        label="✏️ Custom Voice",
        description="Rely strictly on your pasted style examples and GEPA voice profile.",
        voice_guidance="Follow the user's pasted style examples and compiled voice instructions closely.",
        cta_style="Match the closing style of the user's own examples.",
    ),
}


ARABIC_DIALECT_PRESETS: Dict[str, DialectPreset] = {
    "professional_modern": DialectPreset(
        id="professional_modern",
        label="عربية مهنية سلسة (LinkedIn / X)",
        description="Clean modern professional Arabic without stiff academic phrasing.",
        guidance=(
            "Use clean, crisp Modern Professional Arabic (عربية مهنية سلسة ومباشرة) suitable for LinkedIn and X. "
            "Keep technical terms natural (English or familiar Arabic), avoid robotic translated clichés like 'في عالم اليوم المتسارع' or 'إطلاق العنان'."
        ),
    ),
    "egyptian_colloquial": DialectPreset(
        id="egyptian_colloquial",
        label="عامية مصرية طبيعية (Facebook / IG)",
        description="Warm, authentic everyday Egyptian Arabic for social feeds and local brands.",
        guidance=(
            "Write in natural, warm Egyptian Colloquial Arabic (عامية مصرية طبيعية قريبة من القارئ) as spoken by smart professionals or trusted local brands. "
            "Avoid exaggerated slang or stiff MSA phrases; sound genuinely conversational."
        ),
    ),
    "gulf_colloquial": DialectPreset(
        id="gulf_colloquial",
        label="خليجية طبيعية (Gulf Arabic)",
        description="Natural Gulf colloquial tone suitable for GCC audiences.",
        guidance=(
            "Write in clean, approachable Gulf Arabic (لهجة خليجية طبيعية ومهذبة) that feels authentic and direct without forced expressions."
        ),
    ),
    "levantine_colloquial": DialectPreset(
        id="levantine_colloquial",
        label="شامية طبيعية (Levantine Arabic)",
        description="Warm, articulate Levantine Arabic for Jordan, Lebanon, Syria, and Palestine audiences.",
        guidance=(
            "Write in natural, warm Levantine Arabic (لهجة شامية مثقفة وطبيعية) that sounds articulate, direct, and genuinely human without forced clichés."
        ),
    ),
    "formal_msa": DialectPreset(
        id="formal_msa",
        label="فصحى رسمية (Formal MSA)",
        description="Polished Modern Standard Arabic for institutional or formal publishing.",
        guidance=(
            "Write in clear, accurate Formal Modern Standard Arabic (فصحى رسمية متزنة ودقيقة) with strong clarity and zero AI filler."
        ),
    ),
}


WARMTH_LEVEL_PRESETS: Dict[str, WarmthPreset] = {
    "formal_calm": WarmthPreset(
        id="formal_calm",
        label="🧊 فصحى حديثة رايقة (Formal Calm)",
        short_label="فصحى حديثة رايقة",
        description="Clean, calm modern Arabic with clear authority and zero bureaucratic stiffness.",
        guidance=(
            "Keep the register calm, modern, and publication-grade (فصحى حديثة رايقة ومباشرة) — "
            "measured distance, sharp clarity, zero slang and zero robotic newsroom clichés."
        ),
        recommended_pack_id="",
        recommended_dialect="formal_msa",
    ),
    "white_arabic": WarmthPreset(
        id="white_arabic",
        label="🌍 عربي أبيض مثقّف (White Arabic)",
        short_label="عربي أبيض مثقّف",
        description="Warm pan-Arab educated Arabic understood effortlessly across Egypt, GCC, and the Levant.",
        guidance=(
            "Use warm, accessible Pan-Arab White Arabic (عربي أبيض مثقّف وسلس) that resonates across "
            "Egypt, the Gulf, and the Levant — human and approachable without heavy local slang or stiff MSA."
        ),
        recommended_pack_id="white_arabic_tech",
        recommended_dialect="professional_modern",
    ),
    "educated_egyptian": WarmthPreset(
        id="educated_egyptian",
        label="💼 عامية شغل ومهنية (Educated Colloquial)",
        short_label="عامية شغل ومهنية",
        description="Grounded, peer-to-peer colloquial voice for founders, engineers, and professionals.",
        guidance=(
            "Use educated, calm spoken colloquial Arabic (عامية مهنية رايقة مثل قعدة ناس فاهمة في الشغل) — "
            "warm and credible, preserving English technical/brand terms cleanly without forced jokes."
        ),
        recommended_pack_id="egyptian_tech_builder",
        recommended_dialect="egyptian_colloquial",
    ),
    "warm_brand": WarmthPreset(
        id="warm_brand",
        label="🤝 عامية قريبة ودافئة (Warm & Conversational)",
        short_label="عامية قريبة ودافئة",
        description="Close, friendly everyday voice for brands, stores, creators, and community feeds.",
        guidance=(
            "Use close, warm conversational colloquial Arabic (عامية قريبة ودافئة وكلام من القلب للعميل) — "
            "relatable, concrete, and inviting without pushy ad hype."
        ),
        recommended_pack_id="egyptian_business_brand",
        recommended_dialect="egyptian_colloquial",
    ),
}


STEERING_PRESETS: Dict[str, SteeringPreset] = {
    "shorter": SteeringPreset(
        id="shorter",
        label="✂️ 30% Shorter",
        instruction=(
            "Trim roughly 30% of the word count by cutting fluff, filler transitions, and repetition. "
            "Preserve every core fact, concrete number, and the main takeaway."
        ),
    ),
    "sharper_hook": SteeringPreset(
        id="sharper_hook",
        label="🔥 Sharper Hook",
        instruction=(
            "Rewrite the opening 1–2 lines to create an immediate scroll-stopping hook with a sharp contrast, "
            "concrete tension, or bold observation. Keep the rest of the body aligned and factual."
        ),
    ),
    "egyptian_arabic": SteeringPreset(
        id="egyptian_arabic",
        label="🇪🇬 Natural Egyptian Arabic",
        instruction=(
            "Rewrite the post in natural, warm Egyptian Colloquial Arabic (عامية مصرية طبيعية) "
            "preserving all facts and keeping technical terms natural."
        ),
        force_language="ar",
        force_dialect="egyptian_colloquial",
    ),
    "sales_cta": SteeringPreset(
        id="sales_cta",
        label="🎯 Add Sales / DM CTA",
        instruction=(
            "Strengthen the closing with a clear, friendly, non-spammy call-to-action inviting readers to "
            "DM, comment for details, or take the next step while preserving all original facts."
        ),
    ),
    "calmer": SteeringPreset(
        id="calmer",
        label="🧊 Calmer / Less Hype",
        instruction=(
            "Dial down hype, exclamation marks, and marketing buzzwords. Make the voice grounded, calm, "
            "and matter-of-fact like an experienced practitioner."
        ),
    ),
    "lock_hook": SteeringPreset(
        id="lock_hook",
        label="🔒 Lock First Line & Rewrite Body",
        instruction=(
            "Keep the exact opening first line (hook) completely unchanged and rewrite ONLY the body "
            "below it so it flows seamlessly from the locked hook with sharper structure and payoff."
        ),
        lock_first_line=True,
    ),
}


PLATFORM_ALIASES: Dict[str, str] = {"single": "x_single", "thread": "x_thread"}


def get_platform_profile(platform_id: str) -> PlatformProfile:
    """Resolve platform_id (including legacy 'single'/'thread') to its PlatformProfile."""
    resolved = PLATFORM_ALIASES.get(platform_id, platform_id)
    return PLATFORM_PROFILES.get(resolved, PLATFORM_PROFILES[DEFAULT_PLATFORM_ID])


def get_persona_preset(persona_id: str) -> PersonaPreset:
    return PERSONA_PRESETS.get(persona_id, PERSONA_PRESETS[DEFAULT_PERSONA_ID])


def get_arabic_dialect_preset(dialect_id: str) -> DialectPreset:
    return ARABIC_DIALECT_PRESETS.get(
        dialect_id, ARABIC_DIALECT_PRESETS[DEFAULT_ARABIC_DIALECT]
    )


def get_warmth_preset(warmth_level: Optional[str]) -> Optional[WarmthPreset]:
    """Resolve a Warmth / Register Dial level ID, or return None if empty/'auto'."""
    clean = (warmth_level or "").strip()
    if not clean or clean.lower() == "auto":
        return None
    return WARMTH_LEVEL_PRESETS.get(clean)


def resolve_effective_dialect(
    arabic_dialect: str = DEFAULT_ARABIC_DIALECT,
    register_pack: Optional[RegisterPack] = None,
    warmth_level: Optional[str] = None,
    dialect_override: Optional[str] = None,
) -> str:
    """
    Resolve the single authoritative Arabic dialect across `dialect_override`,
    `register_pack`, `arabic_dialect`, and `warmth_level` so prompts and Drift Gate
    never contradict each other.
    - Explicit `dialect_override` (e.g., steering preset `force_dialect`) wins unconditionally.
    - `formal_calm` -> `formal_msa`
    - `white_arabic` -> `professional_modern`
    - `educated_egyptian` / `warm_brand` -> preserve active colloquial dialect (Egyptian/Gulf/Levantine)
      or shift non-colloquial defaults to `egyptian_colloquial`.
    """
    clean_override = (dialect_override or "").strip()
    if clean_override:
        return clean_override
    base_dialect = (
        (register_pack.dialect if register_pack and register_pack.dialect else arabic_dialect)
        or DEFAULT_ARABIC_DIALECT
    ).strip()
    warmth_preset = get_warmth_preset(warmth_level)
    if warmth_preset is None:
        return base_dialect
    if warmth_preset.id == "formal_calm":
        return "formal_msa"
    if warmth_preset.id == "white_arabic":
        return "professional_modern"
    # Warmth is colloquial (`educated_egyptian` or `warm_brand`): keep regional colloquial dialect if set
    if base_dialect.endswith("_colloquial"):
        return base_dialect
    return warmth_preset.recommended_dialect or "egyptian_colloquial"


def get_steering_preset(preset_id: str) -> SteeringPreset:
    return STEERING_PRESETS[preset_id]


if TYPE_CHECKING:
    from post_optimizer.core.prompt_formatting import (
        build_conditional_policy_lines as build_conditional_policy_lines,
    )
    from post_optimizer.core.prompt_formatting import (
        build_platform_context_note as build_platform_context_note,
    )


def __getattr__(name: str) -> Any:
    """Lazy backwards-compatible re-export for prompt builders moved to `core.prompt_formatting`."""
    if name in ("build_conditional_policy_lines", "build_platform_context_note"):
        from post_optimizer.core import prompt_formatting

        return getattr(prompt_formatting, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
