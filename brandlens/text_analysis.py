"""Rule-based and statistical text analysis of captions and hashtags.

This is NOT a trained language model or deep learning. It uses VADER (a
sentiment word list with rules), TF-IDF (word weighting) and visible
keyword rules. It never reads the labels file.
"""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from brandlens import config

# VADER's commonly used cut-off for positive / negative
SENTIMENT_THRESHOLD = 0.05
KEYWORDS_PER_POST = 5

# Verbs counted as a call to action only when they START a sentence
CTA_VERBS = [
    "buy", "choose", "click", "comment", "follow", "grab", "join", "order",
    "save", "share", "shop", "tag", "tell", "try", "visit",
]
# Phrases counted as a call to action anywhere in the caption
CTA_PHRASES = [
    "buy now", "shop now", "order now", "click now", "link in bio",
    "learn more", "sign up", "do not miss", "don't miss", "what will you",
]


def _clean_text(value):
    """Turn a missing value into "" and trim spaces."""
    return "" if pd.isna(value) else str(value).strip()


def _caption_words(text):
    """Remove links and hashtags so only the caption's own words remain."""
    return re.sub(r"https?://\S+|#\w+", " ", text).strip()


def _find_terms(text, terms):
    """Return the terms present as whole words (plural s/es also counts)."""
    return [
        term for term in terms
        if re.search(rf"\b{re.escape(term)}(?:s|es)?\b", text, re.IGNORECASE)
    ]


def split_hashtags(value):
    """Return the unique hashtags in a string, keeping their first spelling."""
    unique = {}
    for tag in re.findall(r"#\w+", _clean_text(value)):
        unique.setdefault(tag.lower(), tag)
    return list(unique.values())


def find_ctas(caption):
    """Return the call-to-action verbs and phrases found in one caption."""
    text = _clean_text(caption).lower().replace("\u2019", "'")
    found = [phrase for phrase in CTA_PHRASES if phrase in text]
    for sentence in re.split(r"[.!?\n]+", text):
        words = re.findall(r"[a-z']+", sentence)
        if words and words[0] in CTA_VERBS:
            found.append(words[0])
    return list(dict.fromkeys(found))


def _build_tfidf(captions):
    """Return (matrix, terms), or (None, None) if there are no usable words."""
    stop_words = list(ENGLISH_STOP_WORDS | {config.BRAND_NAME.lower()})
    vectorizer = TfidfVectorizer(stop_words=stop_words)
    try:
        matrix = vectorizer.fit_transform(captions)
    except ValueError:  # every caption is empty or only stop words
        return None, None
    return matrix, vectorizer.get_feature_names_out()


def extract_keywords(df, top_n=15):
    """Rank keywords across all captions by average TF-IDF weight."""
    captions = [_caption_words(_clean_text(c)) for c in df["caption"]]
    matrix, terms = _build_tfidf(captions)
    if matrix is None:
        return pd.DataFrame(columns=["keyword", "mean_tfidf", "post_count"])

    table = pd.DataFrame({
        "keyword": terms,
        "mean_tfidf": np.asarray(matrix.mean(axis=0)).ravel(),
        "post_count": np.asarray((matrix > 0).sum(axis=0)).ravel(),
    })
    table = table.sort_values(["mean_tfidf", "keyword"], ascending=[False, True])
    return table.head(top_n).reset_index(drop=True)


def _keywords_per_post(captions):
    matrix, terms = _build_tfidf(captions)
    if matrix is None:
        return [[] for _ in captions]

    results = []
    for row in matrix:
        weights = row.toarray().ravel()
        best = np.argsort(-weights, kind="stable")[:KEYWORDS_PER_POST]
        results.append([str(terms[i]) for i in best if weights[i] > 0])
    return results


def analyse_text(df):
    """Analyse every post. Returns one row per post; df is not changed."""
    missing = {"post_id", "caption", "hashtags"} - set(df.columns)
    if missing:
        raise ValueError(f"analyse_text needs these columns: {sorted(missing)}")

    captions = [_clean_text(c) for c in df["caption"]]
    words_only = [_caption_words(c) for c in captions]
    keywords = _keywords_per_post(words_only)
    analyser = SentimentIntensityAnalyzer()
    brand_tags = {tag.lower() for tag in config.BRAND_HASHTAGS}

    rows = []
    for post_id, caption, text, hashtags, post_keywords in zip(
        df["post_id"], captions, words_only, df["hashtags"], keywords
    ):
        # Sentiment: positive or negative wording only
        score = analyser.polarity_scores(text)["compound"] if text else 0.0
        if not text:
            label = "no_text"
        elif score >= SENTIMENT_THRESHOLD:
            label = "positive"
        elif score <= -SENTIMENT_THRESHOLD:
            label = "negative"
        else:
            label = "neutral"

        tags = split_hashtags(f"{caption} {_clean_text(hashtags)}")
        matched_tags = [tag for tag in tags if tag.lower() in brand_tags]

        audience_matches = {
            name: _find_terms(text, terms)
            for name, terms in config.AUDIENCE_KEYWORDS.items()
        }
        counts = {name: len(found) for name, found in audience_matches.items()}
        best = max(counts.values(), default=0)
        leaders = [name for name, count in counts.items() if count == best]
        if best == 0:
            primary = "unclear"
        else:
            primary = leaders[0] if len(leaders) == 1 else "mixed"

        ctas = find_ctas(text)

        rows.append({
            "post_id": post_id,
            "word_count": len(re.findall(r"\b[\w'-]+\b", text)),
            "sentiment_score": score,
            "sentiment_label": label,
            "keywords": post_keywords,
            "tone_words_found": _find_terms(text, config.BRAND_TONE_WORDS),
            "exclamation_count": text.count("!"),
            "all_caps_words": len(re.findall(r"\b[A-Z]{3,}\b", text)),
            "hashtag_list": tags,
            "brand_hashtags_found": matched_tags,
            "brand_hashtag_share": len(matched_tags) / len(tags) if tags else 0.0,
            "audience_matches": {k: v for k, v in audience_matches.items() if v},
            **{f"audience_{name}": count for name, count in counts.items()},
            "primary_audience": primary,
            "cta_found": ctas,
            "has_cta": bool(ctas),
        })

    return pd.DataFrame(rows, index=df.index)