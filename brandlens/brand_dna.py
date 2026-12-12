"""Explainable Brand DNA fingerprint built from the existing analysis results.

The fingerprint DESCRIBES what the supplied posts contain. It is not a
trained model, it does not judge whether a post is on-brand, and it never
reads the labels file.
"""

from collections import Counter

import numpy as np
import pandas as pd

from brandlens import config
from brandlens.text_analysis import _find_terms, extract_keywords

TOP_N = 10
TOP_COLOURS = 6
COLOUR_BUCKET = 32        # RGB values this close together are grouped
MIN_COLOUR_SHARE = 0.05   # a colour covering less is not counted for a post

# Visible keyword lists. Edit these to change what counts as a theme.
THEME_KEYWORDS = {
    "refill_and_waste": ["refill", "plastic", "disposable", "single-use",
                         "recycle", "planet"],
    "daily_routine": ["morning", "daily", "tomorrow", "routine"],
    "study_and_work": ["study", "exam", "campus", "class", "office",
                       "meeting", "desk", "commute"],
    "active_lifestyle": ["gym", "workout", "run", "yoga", "hydrate"],
    "promotion_and_sales": ["sale", "deal", "order", "buy", "luxury", "party"],
}

LIMITATIONS = [
    "All posts, media and engagement are SYNTHETIC and EcoSip is fictional.",
    "The fingerprint covers every post supplied, including any off-brand ones.",
    "Sentiment is positive or negative wording, not brand tone.",
    "Audience signals are keyword matches, not real audience demographics.",
    "Themes are caption keyword matches, not understanding of images or video.",
    "Colours and pixel statistics only: no object, action or audio recognition.",
    "Generated media colours are deliberately tied to the fictional brand "
    "palette through hashtags, so visual agreement is not independent evidence.",
]


def _share(count, total):
    """Fraction of posts, safe when there are no posts."""
    return round(count / total, 4) if total else 0.0


def _ranked(counter, total, top_n=TOP_N):
    """Turn a Counter into a sorted list with evidence counts."""
    ordered = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    return [
        {"value": str(value), "post_count": int(count),
         "post_share": _share(count, total)}
        for value, count in ordered[:top_n]
    ]


def _count_lists(column, top_n=TOP_N):
    """Count in how many posts each item of a list column appears."""
    counter = Counter()
    for items in column:
        if isinstance(items, list):
            counter.update(set(items))
    return _ranked(counter, len(column), top_n)


def _select(results, post_ids, columns):
    """Return rows for these posts, or None if the results cannot be used."""
    if results is None or not {"post_id", *columns} <= set(results.columns):
        return None
    return results[results["post_id"].isin(post_ids)]


def _summary(values):
    """Mean, minimum and maximum, or None if there are no numbers."""
    numbers = pd.to_numeric(values, errors="coerce").dropna()
    if numbers.empty:
        return None
    return {
        "mean": round(float(numbers.mean()), 4),
        "min": round(float(numbers.min()), 4),
        "max": round(float(numbers.max()), 4),
    }


def _aggregate_palette(rows):
    """Combine per-file palettes. Every file has the same total weight."""
    weight = Counter()
    rgb_sum = {}
    files = Counter()
    used = 0

    for colours, shares in zip(rows["palette"], rows["palette_shares"]):
        if not isinstance(colours, list) or not colours:
            continue
        used += 1
        in_this_file = Counter()
        for colour, share in zip(colours, shares):
            rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)])
            key = tuple(int(v) for v in rgb // COLOUR_BUCKET)
            weight[key] += share
            rgb_sum[key] = rgb_sum.get(key, 0) + rgb * share
            in_this_file[key] += share
        files.update(k for k, s in in_this_file.items() if s >= MIN_COLOUR_SHARE)

    ordered = sorted(weight, key=lambda k: (-weight[k], k))[:TOP_COLOURS]
    return [
        {
            "hex": "#{:02X}{:02X}{:02X}".format(
                *(int(v) for v in np.round(rgb_sum[key] / weight[key]))
            ),
            "average_area_share": round(float(weight[key] / used), 4),
            "file_count": int(files[key]),
        }
        for key in ordered
        if weight[key] > 0
    ]


def _text_identity(posts, text):
    if text is None or text.empty:
        return {"available": False, "posts_analysed": 0}
    total = len(text)
    brand_tags = {tag.lower(): tag for tag in config.BRAND_HASHTAGS}
    tags = text["hashtag_list"].apply(
        lambda items: [brand_tags.get(t.lower(), t) for t in items]
    )
    brand = text["brand_hashtags_found"].apply(
        lambda items: [brand_tags.get(t.lower(), t) for t in items]
    )
    keywords = extract_keywords(posts, top_n=TOP_N)
    sentiment = Counter(text["sentiment_label"])

    return {
        "available": True,
        "posts_analysed": total,
        "keywords": [
            {"keyword": str(row.keyword),
             "mean_tfidf": round(float(row.mean_tfidf), 4),
             "post_count": int(row.post_count)}
            for row in keywords.itertuples(index=False)
        ],
        "brand_hashtags": _count_lists(brand),
        "all_hashtags": _count_lists(tags),
        "tone_words": _count_lists(text["tone_words_found"]),
        "posts_with_tone_word": int(text["tone_words_found"].str.len().gt(0).sum()),
        "call_to_action": {
            "posts_with_cta": int(text["has_cta"].sum()),
            "patterns": _count_lists(text["cta_found"]),
        },
        "writing_style": {
            "average_word_count": round(float(text["word_count"].mean()), 2),
            "posts_with_exclamation": int(text["exclamation_count"].gt(0).sum()),
            "posts_with_all_caps_word": int(text["all_caps_words"].gt(0).sum()),
        },
        "sentiment_distribution": {
            "note": "Wording polarity (VADER). This is not brand tone.",
            "counts": {str(k): int(v) for k, v in sorted(sentiment.items())},
        },
    }


def _audience_signals(text):
    if text is None or text.empty:
        return {"available": False, "posts_analysed": 0}
    total = len(text)
    segments = {}
    for name in config.AUDIENCE_KEYWORDS:
        matched = int(text[f"audience_{name}"].gt(0).sum())
        terms = text["audience_matches"].apply(lambda m: m.get(name, []))
        segments[name] = {
            "posts_matching": matched,
            "post_share": _share(matched, total),
            "matched_terms": _count_lists(terms),
        }
    primary = Counter(text["primary_audience"])
    return {
        "available": True,
        "posts_analysed": total,
        "method": "keyword matching on captions",
        "segments": segments,
        "primary_audience_counts": {
            str(k): int(v) for k, v in sorted(primary.items())
        },
    }


def _visual_section(results, status_column):
    """Summarise one media type (images or videos)."""
    if results is None:
        return {"available": False, "files_analysed": 0}
    # Skip rows that belong to the other media type
    relevant = results[~results[status_column].isin(["not_image", "not_video"])]
    ok = relevant[relevant[status_column] == "ok"]
    return {
        "available": not ok.empty,
        "files_analysed": int(len(ok)),
        "files_failed": int(len(relevant) - len(ok)),
        "palette": _aggregate_palette(ok),
        "brightness": _summary(ok["mean_brightness"]),
        "saturation": _summary(ok["mean_saturation"]),
    }


def _content_identity(posts):
    total = len(posts)
    if total == 0:
        return {"available": False, "posts_analysed": 0}

    themes = {}
    for name, terms in THEME_KEYWORDS.items():
        found = posts["caption"].fillna("").astype(str).apply(
            lambda caption: _find_terms(caption, terms)
        )
        matched = int(found.str.len().gt(0).sum())
        themes[name] = {
            "posts_matching": matched,
            "post_share": _share(matched, total),
            "matched_terms": _count_lists(found),
        }

    return {
        "available": True,
        "posts_analysed": total,
        "platforms": _ranked(Counter(posts["platform"]), total),
        "media_types": _ranked(Counter(posts["media_type"]), total),
        "themes": themes,
    }


def build_brand_dna(posts, text_results=None, image_results=None, video_results=None):
    """Build a JSON-serialisable fingerprint.

    posts: DataFrame from load_posts().
    text_results, image_results, video_results: outputs of analyse_text,
    analyse_images and analyse_videos. Any of them may be None, and the
    matching section is then marked as not available.
    """
    needed = {"post_id", "caption", "platform", "media_type"}
    if posts is None or posts.empty:
        posts = pd.DataFrame(columns=sorted(needed))
    elif not needed <= set(posts.columns):
        raise ValueError(f"posts is missing columns: {sorted(needed - set(posts.columns))}")
    ids = posts["post_id"]

    text = _select(text_results, ids, [
        "hashtag_list", "brand_hashtags_found", "tone_words_found", "has_cta",
        "cta_found", "word_count", "exclamation_count", "all_caps_words",
        "sentiment_label", "audience_matches", "primary_audience",
        *(f"audience_{name}" for name in config.AUDIENCE_KEYWORDS),
    ])
    visual_columns = ["palette", "palette_shares", "mean_brightness", "mean_saturation"]
    images = _select(image_results, ids, ["image_status", *visual_columns])
    videos = _select(video_results, ids, ["video_status", *visual_columns])

    return {
        "brand": config.BRAND_NAME,
        "data_source": config.SYNTHETIC_LABEL,
        "posts_supplied": int(len(posts)),
        # What the brand says it is, kept separate from what was observed
        "declared_profile": {
            "description": config.BRAND_DESCRIPTION,
            "colours": list(config.BRAND_COLOURS),
            "tone_words": list(config.BRAND_TONE_WORDS),
            "hashtags": list(config.BRAND_HASHTAGS),
        },
        "text_identity": _text_identity(posts, text),
        "audience_signals": _audience_signals(text),
        "visual_identity": {
            "images": _visual_section(images, "image_status"),
            "videos": _visual_section(videos, "video_status"),
        },
        "content_identity": _content_identity(posts),
        "limitations": list(LIMITATIONS),
    }