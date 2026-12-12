
"""Multimodal content novelty and duplicate detection.

Analyses text, images and sampled video frames to identify:
- Exact duplicates
- Near-duplicate content
- Repeated concepts
- Per-post novelty scores

All similarity thresholds are heuristic, not externally validated.
EcoSip data and generated media are synthetic.
"""

from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS,
)
from sklearn.metrics.pairwise import cosine_similarity

from brandlens import config


REQUIRED_COLUMNS = {
    "post_id",
    "caption",
    "hashtags",
    "media_type",
    "media_path",
}

TEXT_THRESHOLD = 0.82
VISUAL_THRESHOLD = 0.90
CONCEPT_THRESHOLD = 0.55
PAIR_THRESHOLD = 0.72

MAX_VIDEO_FRAMES = 5

EXTRA_STOP_WORDS = {
    "ecosip", "post", "today", "tomorrow", "new",
    "get", "one", "make", "made", "use", "using",
}

STOP_WORDS = set(ENGLISH_STOP_WORDS) | EXTRA_STOP_WORDS


def _safe_text(value):
    """Convert a scalar value into safe text."""
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _normalise_text(value):
    """Normalise text for exact duplicate comparison."""
    text = _safe_text(value).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9#\s]", " ", text)
    return " ".join(text.split())


def _concept_tokens(value):
    """Extract meaningful words for concept-overlap comparison."""
    words = re.findall(r"[a-z0-9]+", _normalise_text(value))

    return {
        word for word in words
        if len(word) > 2 and word not in STOP_WORDS
    }


def _media_path(value):
    """Resolve a media path safely inside the project directory."""
    raw = _safe_text(value).strip()

    if not raw:
        return None

    try:
        root = Path(config.ROOT_DIR).resolve()
        path = (root / raw).resolve()

        if not path.is_relative_to(root):
            return None

        if path.is_file():
            return path

    except (OSError, ValueError, RuntimeError):
        return None

    return None


def _file_hash(path):
    """Calculate SHA-256 for exact file duplicate detection."""
    digest = sha256()

    try:
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    except OSError:
        return None


def _image_hash(path):
    """Calculate a perceptual hash for an image."""
    try:
        with Image.open(path) as image:
            return imagehash.phash(image.convert("RGB"))

    except (
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ):
        return None


def _video_hashes(path):
    """Sample video frames and calculate perceptual hashes."""
    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        capture.release()
        return []

    try:
        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            return []

        positions = np.linspace(
            0,
            max(0, total_frames - 1),
            min(MAX_VIDEO_FRAMES, total_frames),
            dtype=int,
        )

        hashes = []

        for position in np.unique(positions):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))

            success, frame = capture.read()

            if not success or frame is None:
                continue

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            image = Image.fromarray(rgb)
            hashes.append(imagehash.phash(image))

        return hashes

    except (cv2.error, OSError, ValueError):
        return []

    finally:
        capture.release()


def _visual_hashes(path, media_type):
    """Extract perceptual hashes from image or video media."""
    if path is None:
        return []

    if media_type == "image":
        image_hash = _image_hash(path)
        return [image_hash] if image_hash is not None else []

    if media_type == "video":
        return _video_hashes(path)

    return []


def _hash_similarity(hash_a, hash_b):
    """Convert perceptual hash distance into similarity."""
    if hash_a is None or hash_b is None:
        return 0.0

    bit_count = len(hash_a.hash.flatten())

    if bit_count == 0:
        return 0.0

    distance = hash_a - hash_b

    return max(
        0.0,
        1.0 - distance / bit_count,
    )


def _visual_similarity(hashes_a, hashes_b):
    """Compare sampled visual hashes using symmetric matching."""
    if not hashes_a or not hashes_b:
        return None

    similarities = np.array([
        [
            _hash_similarity(hash_a, hash_b)
            for hash_b in hashes_b
        ]
        for hash_a in hashes_a
    ])

    # Average nearest matches in both directions.
    a_to_b = similarities.max(axis=1).mean()
    b_to_a = similarities.max(axis=0).mean()

    return float((a_to_b + b_to_a) / 2)


def _concept_similarity(tokens_a, tokens_b):
    """Calculate Jaccard similarity between concept token sets."""
    if not tokens_a or not tokens_b:
        return 0.0

    union = tokens_a | tokens_b

    if not union:
        return 0.0

    return len(tokens_a & tokens_b) / len(union)


def _text_similarities(texts):
    """Calculate pairwise TF-IDF cosine similarity."""
    if not texts or not any(texts):
        return np.zeros((len(texts), len(texts)))

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words=list(STOP_WORDS),
        max_features=5000,
    )

    try:
        matrix = vectorizer.fit_transform(texts)
        return cosine_similarity(matrix)

    except ValueError:
        return np.zeros((len(texts), len(texts)))


def _validate_posts(posts):
    """Validate the input dataframe."""
    if not isinstance(posts, pd.DataFrame):
        raise TypeError("posts must be a pandas DataFrame.")

    missing = REQUIRED_COLUMNS - set(posts.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if posts["post_id"].isna().any():
        raise ValueError("post_id cannot contain missing values.")

    if posts["post_id"].duplicated().any():
        raise ValueError("post_id values must be unique.")


def analyse_novelty(posts):
    """Analyse content novelty and pairwise similarity."""

    _validate_posts(posts)

    posts = posts.reset_index(drop=True).copy()
    count = len(posts)

    if count == 0:
        raise ValueError("Cannot analyse an empty posts dataframe.")

    texts = [
        _normalise_text(
            f"{_safe_text(row.caption)} "
            f"{_safe_text(row.hashtags)}"
        )
        for row in posts.itertuples(index=False)
    ]

    concepts = [
        _concept_tokens(text)
        for text in texts
    ]

    text_matrix = _text_similarities(texts)

    file_hashes = []
    visual_hashes = []
    media_status = []

    for row in posts.itertuples(index=False):
        path = _media_path(row.media_path)

        if path is None:
            file_hashes.append(None)
            visual_hashes.append([])
            media_status.append("unavailable")
            continue

        file_hash = _file_hash(path)

        hashes = _visual_hashes(
            path,
            _safe_text(row.media_type).lower(),
        )

        file_hashes.append(file_hash)
        visual_hashes.append(hashes)

        if hashes:
            media_status.append("analysed")
        else:
            media_status.append("analysis_failed")

    pair_records = []

    max_similarity = np.zeros(count)
    exact_flags = np.zeros(count, dtype=bool)
    near_flags = np.zeros(count, dtype=bool)
    concept_flags = np.zeros(count, dtype=bool)

    for i, j in combinations(range(count), 2):

        text_sim = float(text_matrix[i, j])

        visual_sim = _visual_similarity(
            visual_hashes[i],
            visual_hashes[j],
        )

        concept_sim = _concept_similarity(
            concepts[i],
            concepts[j],
        )

        # Exact text or byte-identical media.
        exact_text = (
            bool(texts[i])
            and texts[i] == texts[j]
        )

        exact_media = (
            file_hashes[i] is not None
            and file_hashes[i] == file_hashes[j]
        )

        exact = exact_text or exact_media

        # Combine only available evidence.
        signals = []
        weights = []

        signals.append(text_sim)
        weights.append(0.50)

        if visual_sim is not None:
            signals.append(visual_sim)
            weights.append(0.35)

        signals.append(concept_sim)
        weights.append(0.15)

        combined = float(
            np.average(signals, weights=weights)
        )

        if exact:
            combined = 1.0

        # Visual similarity alone is not sufficient
        # to declare two posts near-duplicates.
        near = (
            not exact
            and (
                text_sim >= TEXT_THRESHOLD
                or combined >= PAIR_THRESHOLD
            )
        )

        repeated_concept = (
            not exact
            and not near
            and concept_sim >= CONCEPT_THRESHOLD
        )

        max_similarity[i] = max(
            max_similarity[i],
            combined,
        )

        max_similarity[j] = max(
            max_similarity[j],
            combined,
        )

        if exact:
            exact_flags[i] = True
            exact_flags[j] = True

        if near:
            near_flags[i] = True
            near_flags[j] = True

        if repeated_concept:
            concept_flags[i] = True
            concept_flags[j] = True

        if exact or near or repeated_concept:
            pair_records.append({
                "post_id_1": posts.iloc[i]["post_id"],
                "post_id_2": posts.iloc[j]["post_id"],
                "text_similarity": round(text_sim, 4),
                "visual_similarity": (
                    round(visual_sim, 4)
                    if visual_sim is not None
                    else None
                ),
                "concept_similarity": round(concept_sim, 4),
                "combined_similarity": round(combined, 4),
                "exact_duplicate": exact,
                "near_duplicate": near,
                "repeated_concept": repeated_concept,
            })

    novelty_scores = (
        (1.0 - max_similarity) * 100
    )

    novelty_scores = np.clip(
        novelty_scores,
        0,
        100,
    )

    categories = pd.cut(
        novelty_scores,
        bins=[-0.01, 30, 60, 100],
        labels=["low", "moderate", "high"],
    ).astype(str)

    details = pd.DataFrame({
        "post_id": posts["post_id"].values,
        "media_type": posts["media_type"].values,
        "media_status": media_status,
        "novelty_score": np.round(novelty_scores, 2),
        "max_similarity": np.round(max_similarity, 4),
        "exact_duplicate": exact_flags,
        "near_duplicate": near_flags,
        "repeated_concept": concept_flags,
        "novelty_category": categories,
    })

    pair_columns = [
        "post_id_1",
        "post_id_2",
        "text_similarity",
        "visual_similarity",
        "concept_similarity",
        "combined_similarity",
        "exact_duplicate",
        "near_duplicate",
        "repeated_concept",
    ]

    pairs = pd.DataFrame(
        pair_records,
        columns=pair_columns,
    )

    summary = {
        "posts_analysed": count,
        "exact_duplicate_posts": int(exact_flags.sum()),
        "near_duplicate_posts": int(near_flags.sum()),
        "repeated_concept_posts": int(concept_flags.sum()),
        "duplicate_pairs": int(
            pairs["exact_duplicate"].sum()
        ),
        "near_duplicate_pairs": int(
            pairs["near_duplicate"].sum()
        ),
        "repeated_concept_pairs": int(
            pairs["repeated_concept"].sum()
        ),
        "mean_novelty_score": round(
            float(novelty_scores.mean()), 2
        ),
        "novelty_distribution": {
            "high": int((categories == "high").sum()),
            "moderate": int((categories == "moderate").sum()),
            "low": int((categories == "low").sum()),
        },
        "media_analysis": {
            "analysed": int(
                sum(status == "analysed" for status in media_status)
            ),
            "unavailable": int(
                sum(status == "unavailable" for status in media_status)
            ),
            "failed": int(
                sum(status == "analysis_failed" for status in media_status)
            ),
        },
        "thresholds": {
            "text_similarity": TEXT_THRESHOLD,
            "visual_similarity": VISUAL_THRESHOLD,
            "concept_similarity": CONCEPT_THRESHOLD,
            "combined_similarity": PAIR_THRESHOLD,
        },
        "method": (
            "Novelty is 100 minus the highest combined similarity "
            "to another post. Pairwise signals use available text, "
            "visual and concept evidence."
        ),
        "limitations": [
            "EcoSip posts and media are synthetic.",
            "Perceptual hashes detect visual resemblance, not semantic meaning.",
            "Video analysis samples a maximum of five frames.",
            "TF-IDF and keyword overlap do not understand meaning like an LLM.",
            "Similarity thresholds are heuristic and not externally validated.",
            "A high novelty score does not prove creative originality.",
            "Shared visual styles can create high visual similarity "
            "without indicating duplicate content.",
        ],
        "data_notice": (
            "All supplied EcoSip posts, engagement data and "
            "generated media are synthetic."
        ),
    }

    return {
        "details": details,
        "pairs": pairs,
        "summary": summary,
    }
