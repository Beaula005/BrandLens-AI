
"""Explainable brand consistency scoring for BrandLens-AI.

EcoSip is fictional. The supplied posts and media are synthetic.
Scores are heuristic indicators, not validated real-world measurements.
"""

from collections import Counter
import re

import numpy as np
import pandas as pd

from brandlens import config


REQUIRED_POST_COLUMNS = {
    "post_id", "caption", "hashtags", "media_type",
    "platform", "data_source",
}

COMPONENTS = ("colour", "tone", "message", "hashtag", "audience")

DEFAULT_WEIGHTS = {
    "colour": 0.25,
    "tone": 0.20,
    "message": 0.20,
    "hashtag": 0.20,
    "audience": 0.15,
}

ON_BRAND_TERMS = {
    "sustainable", "sustainability", "reusable", "reuse",
    "refill", "recycle", "planet", "eco", "environment",
    "bottle", "hydration", "water", "waste", "plastic",
    "daily", "simple", "together",
}

OFF_BRAND_TERMS = {
    "luxury", "exclusive", "premium", "expensive",
    "discount", "sale", "fashion", "glamour",
    "aggressive", "irresistible",
}


def _safe_text(value):
    """Convert missing or invalid values to an empty string."""
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _tokens(value):
    """Extract lowercase alphanumeric words."""
    return re.findall(r"\b[a-z0-9]+\b", _safe_text(value).lower())


def _score(value):
    """Clamp a numeric component score to 0–100."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(number):
        return None

    return float(np.clip(number, 0, 100))


def _hex_to_rgb(value):
    """Convert a six-digit hexadecimal colour to RGB."""
    text = _safe_text(value).strip().lstrip("#")

    if not re.fullmatch(r"[0-9a-fA-F]{6}", text):
        return None

    return np.array(
        [int(text[i:i + 2], 16) for i in (0, 2, 4)],
        dtype=float,
    )


def _colour_score(palette):
    """Measure RGB palette proximity to declared brand colours."""
    if not isinstance(palette, (list, tuple)) or not palette:
        return None, "No usable image/video colour palette available."

    brand_colours = [
        _hex_to_rgb(c) for c in config.BRAND_COLOURS
    ]
    brand_colours = [c for c in brand_colours if c is not None]

    if not brand_colours:
        return None, "Declared brand colours are unavailable."

    observed = [
        _hex_to_rgb(c) for c in palette
    ]
    observed = [c for c in observed if c is not None]

    if not observed:
        return None, "Media palette contains no valid hexadecimal colours."

    distances = []

    for colour in observed:
        nearest = min(
            np.linalg.norm(colour - target)
            for target in brand_colours
        )
        distances.append(nearest / np.sqrt(3 * (255 ** 2)))

    similarity = 1 - float(np.mean(distances))

    return round(similarity * 100, 2), (
        f"Compared {len(observed)} observed palette colours "
        f"with {len(brand_colours)} declared brand colours using RGB distance."
    )


def _tone_score(row, caption):
    """Estimate tone alignment from declared vocabulary."""
    brand_words = {
        word.lower() for word in config.BRAND_TONE_WORDS
    }

    words = set(_tokens(caption))
    found = sorted(words & brand_words)

    if not words:
        return None, "Caption is empty; tone cannot be estimated."

    # Vocabulary coverage is a transparent heuristic, not sentiment truth.
    coverage = len(found) / max(len(brand_words), 1)
    score = min(100, coverage * 100)

    return round(score, 2), (
        f"Found {len(found)} declared brand tone words: "
        f"{', '.join(found) if found else 'none'}."
    )


def _message_score(caption):
    """Estimate alignment with the declared brand message vocabulary."""
    words = set(_tokens(caption))

    if not words:
        return None, "Caption is empty; message cannot be evaluated."

    positive = len(words & ON_BRAND_TERMS)
    conflicting = len(words & OFF_BRAND_TERMS)

    total = positive + conflicting

    if total == 0:
        return 50.0, (
            "No matching on-brand or conflicting vocabulary found; "
            "neutral default applied."
        )

    value = positive / total * 100

    return round(value, 2), (
        f"Found {positive} brand-aligned and "
        f"{conflicting} potentially conflicting terms."
    )


def _hashtag_score(row, text_row):
    """Measure use of declared brand hashtags."""
    hashtags = _safe_text(row.get("hashtags", ""))
    tags = {
        tag.lower() for tag in re.findall(r"#\w+", hashtags)
    }

    declared = {
        tag.lower() for tag in config.BRAND_HASHTAGS
    }

    if not tags:
        return 0.0, "No hashtags were supplied."

    found = tags & declared
    value = len(found) / max(len(declared), 1) * 100

    return round(value, 2), (
        f"Found {len(found)} of {len(declared)} declared brand hashtags."
    )


def _audience_score(text_row):
    """Estimate audience relevance using existing audience matches."""
    if text_row is None:
        return None, "Text analysis result is unavailable."

    value = text_row.get("audience_matches")

    if isinstance(value, (list, tuple, set)):
        matches = list(value)
    else:
        matches = []

    if matches:
        return min(100.0, len(matches) * 50.0), (
            f"Existing text analysis identified {len(matches)} audience signals."
        )

    audience = _safe_text(text_row.get("primary_audience", ""))

    if audience and audience.lower() not in {"unclear", "unknown", "nan"}:
        return 50.0, (
            f"One primary audience category was identified: {audience}. "
            "No detailed match list was available."
        )

    return None, "No reliable audience signal was identified."


def _index_by_post_id(frame, name):
    """Build a unique post lookup and reject duplicate IDs."""
    if frame is None:
        return {}

    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")

    if "post_id" not in frame.columns:
        raise ValueError(f"{name} must contain post_id.")

    if frame["post_id"].duplicated().any():
        raise ValueError(f"{name} contains duplicate post_id values.")

    return frame.set_index("post_id", drop=False).to_dict("index")


def _media_palette(post, image_lookup, video_lookup):
    """Return the available image or video palette for one post."""
    post_id = post["post_id"]
    media_type = _safe_text(post.get("media_type", "")).lower()

    if media_type == "image":
        result = image_lookup.get(post_id)

        if not result or result.get("image_status") != "ok":
            return None, "Image analysis unavailable or unsuccessful."

    elif media_type == "video":
        result = video_lookup.get(post_id)

        if not result or result.get("video_status") != "ok":
            return None, "Video analysis unavailable or unsuccessful."

    else:
        return None, "Post has no supported visual media."

    palette = result.get("palette")

    if not isinstance(palette, (list, tuple)) or not palette:
        return None, "Media analysis did not produce a usable palette."

    return palette, "Measured media palette is available."


def _validate_posts(posts):
    if not isinstance(posts, pd.DataFrame):
        raise TypeError("posts must be a pandas DataFrame.")

    missing = REQUIRED_POST_COLUMNS - set(posts.columns)

    if missing:
        raise ValueError(
            f"posts is missing required columns: {sorted(missing)}"
        )

    if posts["post_id"].isna().any():
        raise ValueError("posts contains missing post_id values.")

    if posts["post_id"].duplicated().any():
        raise ValueError("posts contains duplicate post_id values.")


def _normalised_weights(weights):
    supplied = getattr(config, "CONSISTENCY_WEIGHTS", DEFAULT_WEIGHTS)

    if set(supplied) != set(COMPONENTS):
        raise ValueError(
            f"CONSISTENCY_WEIGHTS must contain exactly {COMPONENTS}."
        )

    values = {key: float(supplied[key]) for key in COMPONENTS}

    if any(not np.isfinite(v) or v < 0 for v in values.values()):
        raise ValueError("Consistency weights must be finite and non-negative.")

    total = sum(values.values())

    if total <= 0:
        raise ValueError("At least one consistency weight must be positive.")

    return {key: value / total for key, value in values.items()}


def analyse_consistency(
    posts,
    text_results=None,
    image_results=None,
    video_results=None,
):
    """Score each post and return detailed evidence and aggregate metrics.

    Missing components are excluded from the weighted denominator.
    Scores therefore reflect available evidence only.
    """
    _validate_posts(posts)

    text_lookup = _index_by_post_id(text_results, "text_results")
    image_lookup = _index_by_post_id(image_results, "image_results")
    video_lookup = _index_by_post_id(video_results, "video_results")

    weights = _normalised_weights(None)
    records = []

    for _, post in posts.iterrows():
        post_id = post["post_id"]
        text_row = text_lookup.get(post_id)
        caption = _safe_text(post.get("caption", ""))

        palette, palette_reason = _media_palette(
            post, image_lookup, video_lookup
        )

        colour_value, colour_reason = _colour_score(palette)
        tone_value, tone_reason = _tone_score(None, caption)
        message_value, message_reason = _message_score(caption)
        hashtag_value, hashtag_reason = _hashtag_score(post, text_row)
        audience_value, audience_reason = _audience_score(text_row)

        component_values = {
            "colour": colour_value,
            "tone": tone_value,
            "message": message_value,
            "hashtag": hashtag_value,
            "audience": audience_value,
        }

        component_reasons = {
            "colour": f"{colour_reason} {palette_reason}",
            "tone": tone_reason,
            "message": message_reason,
            "hashtag": hashtag_reason,
            "audience": audience_reason,
        }

        available = [
            name for name, value in component_values.items()
            if value is not None
        ]

        denominator = sum(weights[name] for name in available)

        overall = (
            sum(weights[name] * component_values[name] for name in available)
            / denominator
            if denominator > 0 else None
        )

        record = {
            "post_id": post_id,
            "platform": post["platform"],
            "media_type": post["media_type"],
            "consistency_score": (
                round(float(overall), 2) if overall is not None else np.nan
            ),
            "components_available": len(available),
            "components_missing": len(COMPONENTS) - len(available),
            "evidence_coverage": round(
                sum(weights[name] for name in available) * 100, 2
            ),
            "score_status": (
                "scored" if overall is not None else "insufficient_evidence"
            ),
        }

        for name in COMPONENTS:
            record[f"{name}_score"] = (
                component_values[name]
                if component_values[name] is not None else np.nan
            )
            record[f"{name}_reason"] = component_reasons[name]

        records.append(record)

    details = pd.DataFrame(records)

    valid_scores = details["consistency_score"].dropna()

    summary = {
        "posts_analysed": int(len(details)),
        "posts_scored": int(valid_scores.count()),
        "posts_without_score": int(details["consistency_score"].isna().sum()),
        "mean_score": (
            round(float(valid_scores.mean()), 2)
            if not valid_scores.empty else None
        ),
        "median_score": (
            round(float(valid_scores.median()), 2)
            if not valid_scores.empty else None
        ),
        "score_distribution": {
            "strong_80_100": int((valid_scores >= 80).sum()),
            "moderate_60_79": int(
                ((valid_scores >= 60) & (valid_scores < 80)).sum()
            ),
            "low_below_60": int((valid_scores < 60).sum()),
        },
        "component_means": {
            name: (
                round(float(details[f"{name}_score"].mean()), 2)
                if details[f"{name}_score"].notna().any() else None
            )
            for name in COMPONENTS
        },
        "low_consistency_post_ids": (
            details.loc[
                details["consistency_score"] < 60, "post_id"
            ].tolist()
        ),
        "weights": weights,
        "method": "Weighted heuristic score over available evidence.",
        "data_notice": (
            "EcoSip, posts, engagement values and generated media are synthetic. "
            "Scores are heuristic and are not validated real-world measurements."
        ),
    }

    return {
        "details": details,
        "summary": summary,
    }
