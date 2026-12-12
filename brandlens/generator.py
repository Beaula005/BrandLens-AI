
"""Rule-based, brand-aware social media content generation.

All generated content is a proposal for the fictional EcoSip brand.
The generator uses transparent templates and observed dataset patterns.
It does not call an external LLM.
"""

from collections import Counter
import re

import pandas as pd

from brandlens.config import (
    BRAND_NAME,
    BRAND_TONE_WORDS,
    BRAND_HASHTAGS,
    PLATFORMS,
    SYNTHETIC_LABEL,
)
from brandlens.brand_dna import build_brand_dna


PLATFORM_GUIDANCE = {
    "Instagram": {
        "formats": ["Reel or carousel", "Short visual post", "Story sequence"],
        "tone": "friendly, visual and concise",
        "cta": "Save this idea and share it with a friend.",
    },
    "Facebook": {
        "formats": ["Community post", "Photo post", "Short video"],
        "tone": "conversational and community-focused",
        "cta": "Share your refill routine in the comments.",
    },
    "LinkedIn": {
        "formats": ["Professional insight post", "Team sustainability post", "Document carousel"],
        "tone": "professional, informative and practical",
        "cta": "Share one practical sustainability habit your team follows.",
    },
}


CAMPAIGN_TEMPLATES = [
    {
        "name": "Everyday Refill Challenge",
        "audience": "eco_conscious",
        "format": "Instagram Reel",
        "objective": "Encourage consistent reusable-bottle habits.",
        "hook": "One small refill can become a daily habit.",
        "message": "Show how a simple refill routine can reduce dependence on single-use bottles.",
        "cta": "Start your daily refill challenge.",
    },
    {
        "name": "Campus Hydration Routine",
        "audience": "students",
        "format": "Instagram carousel",
        "objective": "Connect reusable habits with student routines.",
        "hook": "A busy campus day deserves a simple hydration routine.",
        "message": "Present practical refill moments between classes, study sessions and campus activities.",
        "cta": "Share your campus hydration routine.",
    },
    {
        "name": "Workday Refill Reminder",
        "audience": "professionals",
        "format": "LinkedIn post",
        "objective": "Promote reusable habits in the workplace.",
        "hook": "Make sustainability part of your workday.",
        "message": "Show how teams can make reusable choices part of everyday office routines.",
        "cta": "Discuss one sustainable habit at your workplace.",
    },
    {
        "name": "Move More, Refill More",
        "audience": "fitness",
        "format": "Instagram Reel",
        "objective": "Associate hydration with active lifestyles.",
        "hook": "Every active day needs a hydration plan.",
        "message": "Connect exercise, hydration and reusable-bottle habits through an active-day story.",
        "cta": "Plan your next active-day refill.",
    },
    {
        "name": "Refill Together",
        "audience": "mixed",
        "format": "Facebook community post",
        "objective": "Encourage community participation.",
        "hook": "Small habits become stronger when we share them.",
        "message": "Invite people to share everyday refill habits and encourage one another.",
        "cta": "Share your refill moment.",
    },
    {
        "name": "Five-Day Refill Habit",
        "audience": "eco_conscious",
        "format": "Instagram Story series",
        "objective": "Build repeat engagement through a short challenge.",
        "hook": "Can you make refilling a five-day habit?",
        "message": "Create a five-day sequence showing practical ways to remember a reusable bottle.",
        "cta": "Try the five-day refill habit.",
    },
    {
        "name": "Sustainable Team Habits",
        "audience": "professionals",
        "format": "LinkedIn document carousel",
        "objective": "Position reusable habits as a practical team initiative.",
        "hook": "Better workplace habits start with small decisions.",
        "message": "Outline simple team actions that make reusable choices easier to repeat.",
        "cta": "Share this idea with your team.",
    },
    {
        "name": "Active Day Essentials",
        "audience": "fitness",
        "format": "Instagram carousel",
        "objective": "Connect product use with everyday activity.",
        "hook": "What belongs in your active-day routine?",
        "message": "Show a simple routine that includes movement, hydration and reusable choices.",
        "cta": "Save this routine for your next active day.",
    },
    {
        "name": "Refill Not Landfill",
        "audience": "eco_conscious",
        "format": "Facebook photo story",
        "objective": "Increase awareness of reusable alternatives.",
        "hook": "Choose to refill instead of reaching for another disposable bottle.",
        "message": "Communicate the reusable-bottle message through a clear everyday comparison.",
        "cta": "Choose one reusable habit today.",
    },
    {
        "name": "The Daily Refill Story",
        "audience": "mixed",
        "format": "Short-form video",
        "objective": "Present the brand through relatable daily moments.",
        "hook": "A simple bottle can be part of many daily moments.",
        "message": "Tell a short visual story following a reusable bottle through a typical day.",
        "cta": "Make reusable habits part of your day.",
    },
]


AUDIENCE_LABELS = {
    "eco_conscious": "Environmentally conscious audiences",
    "students": "Students and campus communities",
    "fitness": "Fitness and active-lifestyle audiences",
    "professionals": "Working professionals and teams",
    "mixed": "General audiences",
    "unclear": "Audience not clearly identified",
}


PLATFORM_HASHTAGS = {
    "Instagram": [
        "#DailyRefill",
        "#ReusableBottle",
        "#SimpleHabits",
    ],
    "Facebook": [
        "#RefillTogether",
        "#EverydaySustainability",
    ],
    "LinkedIn": [
        "#WorkplaceSustainability",
        "#SustainableHabits",
    ],
}


def _extract_observed_topics(posts, limit=8):
    """Extract frequent meaningful words from historical captions."""

    stop_words = {
        "ecosip",
        "the",
        "and",
        "for",
        "with",
        "from",
        "your",
        "you",
        "our",
        "are",
        "this",
        "that",
        "into",
        "have",
        "has",
        "will",
        "can",
        "make",
        "more",
        "less",
        "every",
        "day",
        "today",
        "tomorrow",
        "small",
        "simple",
        "choose",
        "share",
        "save",
        "keep",
        "stay",
        "just",
        "one",
        "its",
        "their",
        "about",
        "when",
        "what",
        "how",
        "part",
        "together",
    }

    counter = Counter()

    for caption in posts["caption"].fillna("").astype(str):
        words = re.findall(r"\b[a-zA-Z]{3,}\b", caption.lower())

        for word in words:
            if word not in stop_words:
                counter[word] += 1

    return [
        word
        for word, _ in counter.most_common(limit)
    ]


def _observed_audience(posts, text_results=None):
    """Find the strongest audience signal in the supplied analysis."""

    if text_results is None or "primary_audience" not in text_results.columns:
        return "mixed"

    counts = text_results["primary_audience"].value_counts()

    for audience in counts.index:
        if audience not in {"unclear", "mixed"}:
            return audience

    return "mixed"


def _make_caption(theme, platform, audience, topics):
    """Build a natural platform-specific caption."""

    guidance = PLATFORM_GUIDANCE[platform]

    audience_openings = {
        "eco_conscious": "Small sustainable choices matter.",
        "students": "A busy study day needs simple habits.",
        "fitness": "Make hydration part of your active routine.",
        "professionals": "Simple habits can improve a busy workday.",
        "mixed": "Everyday routines are full of small opportunities.",
    }

    opening = audience_openings.get(
        audience,
        audience_openings["mixed"],
    )

    if platform == "Instagram":
        return (
            f"{opening} {theme} brings simple reusable habits "
            f"into everyday life. Keep it simple, stay refreshed "
            f"and choose reusable habits. {guidance['cta']}"
        )

    if platform == "Facebook":
        return (
            f"{opening} Let's make {theme.lower()} part of everyday life. "
            f"Small, practical choices can become meaningful routines. "
            f"{guidance['cta']}"
        )

    return (
        f"{theme}: building practical reusable habits in everyday life. "
        f"For individuals and teams, sustainability becomes more actionable "
        f"when simple choices are repeated consistently. "
        f"{guidance['cta']}"
    )


def _make_video_script(theme, hook, message):
    """Create a storyboard proposal; this does not render a video."""

    scenes = [
        {
            "time": "0-3 seconds",
            "scene": "Opening hook",
            "visual": "A reusable bottle appears in a clean everyday setting.",
            "text_overlay": hook,
        },
        {
            "time": "3-8 seconds",
            "scene": "Daily situation",
            "visual": "Show a relatable moment from a work, study or active routine.",
            "text_overlay": "Small choices matter.",
        },
        {
            "time": "8-15 seconds",
            "scene": "Core message",
            "visual": "Show the bottle being used as part of a reusable routine.",
            "text_overlay": message,
        },
        {
            "time": "15-20 seconds",
            "scene": "Closing call to action",
            "visual": "Finish with a simple brand-colour end card.",
            "text_overlay": "Choose to refill. Make it a habit.",
        },
    ]

    return {
        "title": theme,
        "duration_seconds": 20,
        "hook": hook,
        "scenes": scenes,
        "production_note": (
            "Storyboard proposal only. No video footage is generated."
        ),
        "generation_method": "Rule-based storyboard template",
        "data_source": SYNTHETIC_LABEL,
    }


def generate_platform_content(posts, text_results, dna=None):
    """Generate platform-specific content proposals."""

    if posts.empty:
        return []

    topics = _extract_observed_topics(posts)
    audience = _observed_audience(posts, text_results)

    themes = [
        "Everyday Refill Habit",
        "Sustainable Daily Choices",
        "Refill Together",
    ]

    suggestions = []

    for theme in themes:
        for platform in PLATFORMS:
            guidance = PLATFORM_GUIDANCE[platform]

            caption = _make_caption(
                theme,
                platform,
                audience,
                topics,
            )

            hashtags = list(BRAND_HASHTAGS) + PLATFORM_HASHTAGS[platform]

            suggestions.append(
                {
                    "theme": theme,
                    "platform": platform,
                    "audience": audience,
                    "audience_label": AUDIENCE_LABELS.get(
                        audience,
                        AUDIENCE_LABELS["mixed"],
                    ),
                    "caption": caption,
                    "hashtags": hashtags,
                    "recommended_format": guidance["formats"][0],
                    "tone_direction": guidance["tone"],
                    "cta": guidance["cta"],
                    "observed_topics": topics,
                    "generation_method": "Rule-based template generation",
                    "data_source": SYNTHETIC_LABEL,
                }
            )

    return suggestions


def generate_video_concepts(posts, text_results=None):
    """Generate five short-form video storyboard concepts."""

    if posts.empty:
        return []

    concepts = []

    for template in CAMPAIGN_TEMPLATES[:5]:
        concepts.append(
            _make_video_script(
                template["name"],
                template["hook"],
                template["message"],
            )
        )

    return concepts


def generate_campaign_concepts(posts, text_results, dna=None):
    """Generate ten curated campaign proposals."""

    if posts.empty:
        return []

    observed_topics = _extract_observed_topics(posts)
    overall_audience = _observed_audience(posts, text_results)

    campaigns = []

    for index, template in enumerate(CAMPAIGN_TEMPLATES, start=1):
        audience = template["audience"]

        campaigns.append(
            {
                "campaign_id": f"CMP{index:02d}",
                "name": template["name"],
                "target_audience": audience,
                "audience_label": AUDIENCE_LABELS.get(
                    audience,
                    AUDIENCE_LABELS["mixed"],
                ),
                "format": template["format"],
                "objective": template["objective"],
                "hook": template["hook"],
                "core_message": template["message"],
                "call_to_action": template["cta"],
                "brand_alignment": (
                    "Designed around reusable habits, practical "
                    "sustainability and the EcoSip brand direction."
                ),
                "observed_dataset_audience": overall_audience,
                "observed_topics": observed_topics,
                "generation_method": "Curated campaign template",
                "data_source": SYNTHETIC_LABEL,
            }
        )

    return campaigns


def generate_content_package(posts, text_results, dna=None):
    """Generate the complete content proposal package."""

    if posts.empty:
        return {
            "platform_content": [],
            "video_concepts": [],
            "campaign_concepts": [],
            "generation_notice": (
                "No posts were supplied. Content generation was skipped."
            ),
        }

    if dna is None:
        dna = build_brand_dna(posts)

    platform_content = generate_platform_content(
        posts,
        text_results,
        dna,
    )

    video_concepts = generate_video_concepts(
        posts,
        text_results,
    )

    campaign_concepts = generate_campaign_concepts(
        posts,
        text_results,
        dna,
    )

    return {
        "brand": BRAND_NAME,
        "platform_content": platform_content,
        "video_concepts": video_concepts,
        "campaign_concepts": campaign_concepts,
        "brand_tone_reference": BRAND_TONE_WORDS,
        "generation_notice": (
            "Content is generated using transparent rules and curated "
            "templates. No external LLM is used. These are proposals "
            "for a fictional brand based on a synthetic dataset. "
            "Video concepts are storyboards, not rendered videos."
        ),
        "data_source": SYNTHETIC_LABEL,
    }
