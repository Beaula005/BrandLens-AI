"""Draw SYNTHETIC images and videos for the fictional EcoSip posts.

Every file is a computer-drawn placeholder made of simple shapes. None of it
is a photograph, real brand material or real audience content.

Design rules (they use only the posts CSV, never the labels file):
- Posts with a brand hashtag are drawn in config.BRAND_COLOURS; other posts
  get loud non-brand colours. Colour and hashtags therefore agree by design.
- The drawing is seeded from the caption, so identical captions get identical
  visuals.
- declared_objects is not used.
"""

import hashlib
import random
import sys
from pathlib import Path

# Allow "python scripts/generate_media.py" to import the brandlens package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from brandlens import config  # noqa: E402
from brandlens.data_loader import load_posts  # noqa: E402

SIZE = 480          # images are SIZE x SIZE pixels
VIDEO_SIZE = 320
VIDEO_FPS = 10
VIDEO_FRAMES = 20   # 2 seconds

OFF_BRAND_COLOURS = ["#D50000", "#FF00AA", "#FFD600", "#1A0033", "#FF6D00"]
SCENES = ["studio", "outdoors", "desk", "gym"]


def make_design(caption, hashtags):
    """Choose the colours and layout for one post, repeatably."""
    digest = hashlib.sha256(f"{config.RANDOM_SEED}|{caption}".encode()).hexdigest()
    rng = random.Random(int(digest[:16], 16))

    brand_tags = {tag.lower() for tag in config.BRAND_HASHTAGS}
    on_brand = bool(brand_tags & set(hashtags.lower().split()))

    if on_brand:
        dark, light_green, cream, blue = config.BRAND_COLOURS
        background, ground = rng.choice([(cream, light_green), (light_green, dark)])
        bottle, accent = rng.choice([dark, blue]), blue
    else:
        background, ground, bottle, accent = rng.sample(OFF_BRAND_COLOURS, 4)

    return {
        "on_brand": on_brand,
        "scene": rng.choice(SCENES) if on_brand else "burst",
        "background": background,
        "ground": ground,
        "bottle": bottle,
        "accent": accent,
        "x": rng.randint(150, 330),
        "scale": rng.uniform(0.8, 1.15),
        "dots": [(rng.randint(0, SIZE), rng.randint(0, 250), rng.randint(5, 22))
                 for _ in range(rng.randint(5, 12))],
    }


def draw_scene(draw, design):
    """Draw the background, ground and scene details."""
    accent, ground = design["accent"], design["ground"]
    scene = design["scene"]

    if scene == "burst":  # busy promotional look
        for index, (x, y, _) in enumerate(design["dots"]):
            colour = accent if index % 2 else design["bottle"]
            draw.polygon([(240, 220), (x, 0), (x + 60, y)], fill=colour)
    draw.rectangle([0, 340, SIZE, SIZE], fill=ground)

    if scene == "outdoors":
        draw.ellipse([360, 40, 430, 110], fill=accent)  # sun
        draw.ellipse([-80, 270, 260, 430], fill=ground)  # hills
        draw.ellipse([220, 290, 580, 430], fill=ground)
    elif scene == "desk":
        draw.rectangle([40, 290, 160, 340], fill=accent)  # books
        draw.rectangle([55, 265, 150, 290], fill=design["bottle"])
        draw.rectangle([330, 60, 440, 160], outline=accent, width=8)  # window
    elif scene == "gym":
        draw.rectangle([40, 310, 160, 325], fill=accent)  # dumbbell
        draw.ellipse([25, 285, 65, 350], fill=accent)
        draw.ellipse([135, 285, 175, 350], fill=accent)
    elif scene == "studio":
        for x, y, radius in design["dots"]:
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=ground)


def draw_bottle(draw, design, lift=0):
    """Draw a simple bottle. lift moves it up, for animation."""
    x, scale, colour = design["x"], design["scale"], design["bottle"]
    base = 390 - lift

    def box(left, top, right, bottom):
        return [x + left * scale, base + top * scale,
                x + right * scale, base + bottom * scale]

    draw.ellipse(box(-65, -8, 65, 16), fill="#555555")            # shadow
    draw.rounded_rectangle(box(-50, -220, 50, 0), 28, fill=colour)  # body
    draw.rectangle(box(-24, -250, 24, -205), fill=colour)          # neck
    draw.rounded_rectangle(box(-30, -278, 30, -248), 8, fill="#37474F")  # cap
    draw.rectangle(box(-50, -135, 50, -70), fill="#FFFFFF")        # label
    draw.rectangle(box(-36, -190, -26, -150), fill="#FFFFFF")      # highlight

    name = config.BRAND_NAME if design["on_brand"] else "SALE"
    draw.text((x, base - 102 * scale), name, fill="#111111",
              font=ImageFont.load_default(size=int(24 * scale)), anchor="mm")


def render(design, lift=0):
    """Return one finished SIZE x SIZE picture."""
    image = Image.new("RGB", (SIZE, SIZE), design["background"])
    draw = ImageDraw.Draw(image)
    draw_scene(draw, design)
    draw_bottle(draw, design, lift)

    draw.rectangle([0, SIZE - 24, SIZE, SIZE], fill="#FFFFFF")
    draw.text((SIZE // 2, SIZE - 12), f"{config.SYNTHETIC_LABEL} MEDIA",
              fill="#111111", font=ImageFont.load_default(size=14), anchor="mm")
    return image


def save_image(design, path):
    render(design).save(path, format="PNG", optimize=True)


def save_video(design, path):
    """Write a short clip of the bottle bouncing gently."""
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS,
        (VIDEO_SIZE, VIDEO_SIZE),
    )
    if not writer.isOpened():
        raise OSError("OpenCV could not open a video writer (mp4v)")
    try:
        for number in range(VIDEO_FRAMES):
            lift = int(18 * abs(np.sin(2 * np.pi * number / VIDEO_FRAMES)))
            frame = render(design, lift).resize((VIDEO_SIZE, VIDEO_SIZE))
            writer.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()

    # VideoWriter can fail silently, so read one frame back
    capture = cv2.VideoCapture(str(path))
    readable, _ = capture.read()
    capture.release()
    if not readable:
        raise OSError("Video was written but cannot be read")


def target_path(relative, media_type):
    """Return the full path, refusing anything outside the media folders."""
    folder, suffix = {
        "image": (config.IMAGE_DIR, ".png"),
        "video": (config.VIDEO_DIR, ".mp4"),
    }[media_type]
    path = (config.ROOT_DIR / relative).resolve()
    if not path.is_relative_to(folder.resolve()) or path.suffix.lower() != suffix:
        raise ValueError(f"expected a {suffix} file inside {folder}")
    return path


def main():
    try:
        posts = load_posts()
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")
        return 1

    created = {"image": [], "video": []}
    failures = []

    for post in posts.itertuples(index=False):
        try:
            path = target_path(post.media_path, post.media_type)
            path.parent.mkdir(parents=True, exist_ok=True)
            design = make_design(post.caption, post.hashtags)
            saver = save_image if post.media_type == "image" else save_video
            saver(design, path)
            created[post.media_type].append(post.media_path)
        except (OSError, ValueError, cv2.error) as error:
            failures.append(f"{post.post_id} {post.media_path}: {error}")

    for relative in created["image"] + created["video"]:
        print(f"  created {relative}")

    print(f"\n{config.SYNTHETIC_LABEL} media for fictional brand {config.BRAND_NAME}")
    print(f"Images: {len(created['image'])} | Videos: {len(created['video'])} "
          f"| Failures: {len(failures)}")
    for failure in failures:
        print(f"  FAILED {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())