"""Create SYNTHETIC posts for the fictional EcoSip brand.

Nothing here is real brand history or real audience engagement.
"""

import csv
import random
import sys
from datetime import date, timedelta
from pathlib import Path

# Allow "python scripts/generate_data.py" to import the brandlens package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brandlens import config  # noqa: E402

LABELS_CSV = config.DATA_DIR / "ecosip_labels.csv"
NUM_OFF_BRAND = 20
NUM_DUPLICATES = 6
START_DATE = date(2026, 1, 5)

# Keys must match config.AUDIENCE_KEYWORDS
SITUATIONS = {
    "eco_conscious": [
        "Every refill keeps one more plastic bottle out of the bin.",
        "Small swaps help the planet.",
        "Plastic-free mornings start in your own kitchen.",
        "Why buy new when you can refill?",
    ],
    "students": [
        "Long study session ahead?",
        "Exam week on campus.",
        "Running between class and the library?",
        "Student life moves fast.",
    ],
    "fitness": [
        "Post-workout and ready to hydrate.",
        "Your gym bag has a new regular.",
        "Morning run done.",
        "Roll out the yoga mat and hydrate.",
    ],
    "professionals": [
        "Back-to-back meeting day?",
        "Your office desk deserves an upgrade.",
        "Make the commute a little lighter.",
        "Team coffee break, minus the disposable cups.",
    ],
}
MESSAGES = [
    "Choose a {tone} habit with {brand}.",
    "{brand} keeps it {tone}.",
    "Think {tone}, carry {brand}.",
    "Our {tone} pick: the {brand} bottle.",
]
CLOSERS = [
    "What will you fill it with?",
    "Share your refill spot.",
    "Tag someone who would join you.",
    "Save this for tomorrow.",
    "Tell us your routine.",
]
ON_BRAND_OBJECTS = {
    "eco_conscious": ["reusable bottle", "plant", "tote bag"],
    "students": ["reusable bottle", "books", "laptop"],
    "fitness": ["reusable bottle", "yoga mat", "running shoes"],
    "professionals": ["reusable bottle", "laptop", "notebook"],
}

OFF_BRAND_HOOKS = [
    "MEGA SALE!!!", "HURRY, ONLY TODAY!!!", "You will NOT believe this!",
    "Party all night!", "Luxury is everything.",
]
OFF_BRAND_BODIES = [
    "Grab single-use party cups in bulk.", "Upgrade your sports car style.",
    "Fast fashion haul just dropped.", "Buy more, toss the old stuff.",
    "Flash deals on gadgets you never knew you wanted.",
]
OFF_BRAND_CLOSERS = ["Click NOW!", "Do not miss out!", "Order before midnight!"]
OFF_BRAND_HASHTAGS = ["#MegaSale", "#LuxuryLife", "#PartyTime", "#BuyNow", "#Trending"]
OFF_BRAND_OBJECTS = ["sports car", "plastic cup", "shopping bags", "neon sign", "handbag"]


def unique_caption(rng, used, builder):
    """Build captions until we get one that has not been used."""
    while True:
        caption = builder(rng)
        if caption not in used:
            used.add(caption)
            return caption


def on_brand_content(rng, used):
    audience = rng.choice(list(config.AUDIENCE_KEYWORDS))

    def build(r):
        message = r.choice(MESSAGES).format(
            tone=r.choice(config.BRAND_TONE_WORDS), brand=config.BRAND_NAME
        )
        return f"{r.choice(SITUATIONS[audience])} {message} {r.choice(CLOSERS)}"

    return {
        "caption": unique_caption(rng, used, build),
        "hashtags": " ".join(rng.sample(config.BRAND_HASHTAGS, 2)),
        "declared_objects": ";".join(rng.sample(ON_BRAND_OBJECTS[audience], 2)),
    }


def off_brand_content(rng, used):
    def build(r):
        return " ".join(
            r.choice(options)
            for options in (OFF_BRAND_HOOKS, OFF_BRAND_BODIES, OFF_BRAND_CLOSERS)
        )

    return {
        "caption": unique_caption(rng, used, build),
        "hashtags": " ".join(rng.sample(OFF_BRAND_HASHTAGS, 3)),
        "declared_objects": ";".join(rng.sample(OFF_BRAND_OBJECTS, 2)),
    }


def engagement(rng, platform, media_type):
    """Invented numbers: platform and media type effects plus random noise."""
    # Same order as config.PLATFORMS
    reach_ranges = dict(zip(config.PLATFORMS, [(1500, 8000), (1000, 6000), (500, 4000)]))
    like_rates = dict(zip(config.PLATFORMS, [0.060, 0.035, 0.030]))

    reach = rng.randint(*reach_ranges[platform])
    boost = 1.25 if media_type == "video" else 1.0
    likes = int(reach * like_rates[platform] * boost * rng.uniform(0.6, 1.4))
    return {
        "reach": reach,
        "likes": likes,
        "comments": int(likes * rng.uniform(0.03, 0.12)),
        "shares": int(likes * rng.uniform(0.02, 0.10)),
        "saves": int(likes * rng.uniform(0.02, 0.15)),
    }


def generate():
    """Return (posts, labels). The same seed gives the same output."""
    rng = random.Random(config.RANDOM_SEED)
    off_brand = set(rng.sample(range(config.NUM_POSTS), NUM_OFF_BRAND))
    later_on_brand = [i for i in range(10, config.NUM_POSTS) if i not in off_brand]
    duplicates = set(rng.sample(later_on_brand, NUM_DUPLICATES))

    posts, labels, used, originals = [], [], set(), []

    for i in range(config.NUM_POSTS):
        post_id = f"ES{i + 1:03d}"
        platform = rng.choice(config.PLATFORMS)
        media_type = "video" if rng.random() < 0.25 else "image"
        duplicate_of = ""

        if i in duplicates:
            source = rng.choice(originals)
            duplicate_of = source["post_id"]
            content = {k: source[k] for k in ("caption", "hashtags", "declared_objects")}
            if rng.random() < 0.5:  # near-duplicate instead of exact copy
                content["caption"] += " Refill today."
        elif i in off_brand:
            content = off_brand_content(rng, used)
        else:
            content = on_brand_content(rng, used)

        folder = config.VIDEO_DIR if media_type == "video" else config.IMAGE_DIR
        suffix = ".mp4" if media_type == "video" else ".png"

        post = {
            "post_id": post_id,
            "date": (START_DATE + timedelta(days=3 * i)).isoformat(),
            "platform": platform,
            "media_type": media_type,
            "media_path": (folder / f"{post_id}{suffix}").relative_to(config.ROOT_DIR).as_posix(),
            "data_source": config.SYNTHETIC_LABEL,
            **content,
            **engagement(rng, platform, media_type),
        }
        posts.append(post)
        labels.append({
            "post_id": post_id,
            "intended_brand_fit": "off_brand" if i in off_brand else "on_brand",
            "duplicate_of": duplicate_of,
            "data_source": config.SYNTHETIC_LABEL,
        })
        if i not in off_brand and i not in duplicates:
            originals.append(post)

    return posts, labels


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    for folder in (config.DATA_DIR, config.IMAGE_DIR, config.VIDEO_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    posts, labels = generate()
    write_csv(config.POSTS_CSV, config.POST_COLUMNS, posts)
    write_csv(LABELS_CSV, list(labels[0]), labels)

    off = sum(row["intended_brand_fit"] == "off_brand" for row in labels)
    dup = sum(bool(row["duplicate_of"]) for row in labels)
    print(f"{config.SYNTHETIC_LABEL} data created for fictional brand {config.BRAND_NAME}")
    print(f"Posts: {len(posts)} | on-brand: {len(posts) - off} | off-brand: {off} | planted duplicates: {dup}")
    print(f"Posts file: {config.POSTS_CSV.relative_to(config.ROOT_DIR)}")
    print(f"Labels file: {LABELS_CSV.relative_to(config.ROOT_DIR)}")


if __name__ == "__main__":
    main()