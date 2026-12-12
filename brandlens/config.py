"""Shared settings for BrandLens-AI.

EcoSip is a FICTIONAL brand. All posts and engagement values are SYNTHETIC.
"""

from pathlib import Path

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "synthetic"
IMAGE_DIR = DATA_DIR / "images"
VIDEO_DIR = DATA_DIR / "videos"
POSTS_CSV = DATA_DIR / "ecosip_posts.csv"

# Reproducibility and assignment counts
RANDOM_SEED = 42
NUM_POSTS = 100
NUM_CAMPAIGNS = 10

SYNTHETIC_LABEL = "SYNTHETIC"
PLATFORMS = ["Instagram", "Facebook", "LinkedIn"]

# Fictional brand profile
BRAND_NAME = "EcoSip"
BRAND_DESCRIPTION = "A fictional brand of reusable drink bottles."
BRAND_COLOURS = ["#2E7D32", "#81C784", "#F1F8E9", "#0277BD"]
BRAND_TONE_WORDS = ["refresh", "sustainable", "simple", "together", "daily"]
BRAND_HASHTAGS = ["#EcoSip", "#SipSustainably", "#RefillNotLandfill"]

# Transparent word lists for heuristic audience relevance
AUDIENCE_KEYWORDS = {
    "eco_conscious": ["plastic", "sustainable", "recycle", "planet", "refill"],
    "students": ["campus", "class", "study", "exam", "student"],
    "fitness": ["gym", "run", "workout", "hydrate", "yoga"],
    "professionals": ["office", "work", "meeting", "commute", "team"],
}

# Columns of the posts CSV
POST_COLUMNS = [
    "post_id", "date", "platform", "caption", "hashtags",
    "media_type", "media_path", "declared_objects",
    "reach", "likes", "comments", "shares", "saves", "data_source",
]

# Heuristic weights (our design choice, not learned from data)
CONSISTENCY_WEIGHTS = {
    "colour": 0.25,
    "tone": 0.20,
    "message": 0.20,
    "hashtag": 0.20,
    "audience": 0.15,
}