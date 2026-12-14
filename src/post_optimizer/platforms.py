"""
Platform profiles, Voice/Goal persona presets, and platform-specific prompt helpers (v8).
Designed to serve both technical creators (X/LinkedIn) and businesses/brands (Facebook/Instagram)
in both English and Arabic.
"""

from typing import Dict, List

from post_optimizer.constants import (
    DEFAULT_CATEGORIES,
    DEFAULT_PERSONA_ID,
    DEFAULT_PLATFORM_ID,
    DEFAULT_THREAD_CATEGORIES,
)
from post_optimizer.models import CategoryConfig, PersonaPreset, PlatformProfile


def _cats(raw: List[Dict[str, object]]) -> List[CategoryConfig]:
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
        default_categories=_cats(DEFAULT_CATEGORIES),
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
        default_categories=_cats(DEFAULT_THREAD_CATEGORIES),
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


def get_platform_profile(platform_id: str) -> PlatformProfile:
    """Resolve platform_id (including legacy 'single'/'thread') to its PlatformProfile."""
    alias_map = {"single": "x_single", "thread": "x_thread"}
    resolved = alias_map.get(platform_id, platform_id)
    return PLATFORM_PROFILES.get(resolved, PLATFORM_PROFILES[DEFAULT_PLATFORM_ID])


def get_persona_preset(persona_id: str) -> PersonaPreset:
    return PERSONA_PRESETS.get(persona_id, PERSONA_PRESETS[DEFAULT_PERSONA_ID])


def build_platform_context_note(
    platform: PlatformProfile,
    persona: PersonaPreset,
    language: str = "auto",
) -> str:
    """Build concise, platform + persona + language guidance injected into style/prompt context."""
    if language == "ar":
        lang_rule = "Output Language: Write strictly in natural, fluent Arabic (العربية) appropriate for the platform."
    elif language == "en":
        lang_rule = "Output Language: Write strictly in natural, fluent English."
    else:
        lang_rule = "Output Language: Strictly match the language of input_text (if Arabic -> write in Arabic; if English -> write in English)."

    fold_line = (
        f"Above-the-Fold Rule: Keep the opening hook <= {platform.hook_fold_chars} characters before the first line break."
        if platform.hook_fold_chars
        else ""
    )

    lines = [
        f"Target Platform: {platform.name} (hard max {platform.max_chars} chars per {platform.item_label.lower()}).",
        f"Platform Formatting Rules: {platform.formatting_rules}",
    ]
    if fold_line:
        lines.append(fold_line)
    lines.append(
        f"Voice Persona ({persona.label}): {persona.voice_guidance} {persona.cta_style}"
    )
    lines.append(lang_rule)
    return "\n".join(lines)
