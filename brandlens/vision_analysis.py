"""Pixel-based image analysis: colours, brightness and basic statistics.

This module does NOT detect or recognise objects. It never uses the
declared_objects metadata or the labels file, and never changes any image.
Videos are skipped here; they belong to video_analysis.py.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from brandlens import config

PALETTE_SIZE = 5
ANALYSIS_SIZE = 200  # longest side in pixels; keeps CPU use low

STAT_COLUMNS = [
    "width", "height", "mean_brightness", "contrast",
    "mean_saturation", "colourfulness", "edge_density",
]
RESULT_COLUMNS = [
    "post_id", "media_type", "media_path", "image_status", "error_message",
    "dominant_colour", "palette", "palette_shares", *STAT_COLUMNS,
]


def load_image(path: Path) -> tuple[np.ndarray, int, int]:
    """Open an image and return (small RGB array, original width, height).

    Raises FileNotFoundError, OSError, ValueError or Pillow's
    DecompressionBombError if the file cannot be used.
    """
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)  # respect camera rotation
        width, height = image.size
        rgba = image.convert("RGBA")

    # Put transparent areas on white so hidden pixels do not affect colours
    background = Image.new("RGBA", rgba.size, "white")
    rgb = Image.alpha_composite(background, rgba).convert("RGB")
    # NEAREST keeps original colours instead of inventing blends at edges
    rgb.thumbnail((ANALYSIS_SIZE, ANALYSIS_SIZE), Image.Resampling.NEAREST)
    return np.array(rgb), width, height


def extract_palette(
    rgb: np.ndarray, size: int = PALETTE_SIZE
) -> tuple[list[str], list[float]]:
    """Group pixels by colour with k-means.

    Returns hex colours and the share of pixels in each, largest first.
    """
    pixels = rgb.reshape(-1, 3).astype(np.float32)
    # A plain image may have fewer distinct colours than the palette size
    clusters = min(size, len(np.unique(pixels, axis=0)))

    cv2.setRNGSeed(config.RANDOM_SEED)  # same image gives the same palette
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centres = cv2.kmeans(
        pixels, clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )

    counts = np.bincount(labels.ravel(), minlength=clusters)
    order = [i for i in np.argsort(-counts, kind="stable") if counts[i] > 0]
    colours = [
        "#{:02X}{:02X}{:02X}".format(*np.clip(centres[i].round(), 0, 255).astype(int))
        for i in order
    ]
    shares = [round(float(counts[i] / counts.sum()), 4) for i in order]
    return colours, shares


def image_statistics(rgb: np.ndarray) -> dict[str, float]:
    """Calculate simple statistics from the pixels."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red, green, blue = (rgb[:, :, i].astype(np.float64) for i in range(3))

    # Hasler-Susstrunk colourfulness: spread of red-green and yellow-blue
    rg = red - green
    yb = (red + green) / 2 - blue
    colourfulness = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())

    return {
        "mean_brightness": round(float(grey.mean() / 255), 4),  # 0 dark, 1 light
        "contrast": round(float(grey.std() / 255), 4),
        "mean_saturation": round(float(hsv[:, :, 1].mean() / 255), 4),
        "colourfulness": round(float(colourfulness), 2),
        # Share of pixels on an edge: a rough measure of visual busyness
        "edge_density": round(float((cv2.Canny(grey, 100, 200) > 0).mean()), 4),
    }


def analyse_image(path: str | Path) -> dict:
    """Analyse one image file. Failures are reported, not raised."""
    result = {
        "image_status": "ok", "error_message": "", "dominant_colour": None,
        "palette": [], "palette_shares": [],
        **{column: np.nan for column in STAT_COLUMNS},
    }
    try:
        rgb, width, height = load_image(Path(path))
        colours, shares = extract_palette(rgb)
        result.update(
            width=width, height=height, dominant_colour=colours[0],
            palette=colours, palette_shares=shares, **image_statistics(rgb),
        )
    except FileNotFoundError as error:
        result.update(image_status="missing_file", error_message=str(error))
    except (OSError, ValueError, SyntaxError, cv2.error,
            Image.DecompressionBombError) as error:
        result.update(image_status="unreadable", error_message=f"{path}: {error}")
    return result


def analyse_images(posts: pd.DataFrame) -> pd.DataFrame:
    """Return one row per post, in the same order. posts is not changed."""
    missing = {"post_id", "media_type", "media_path"} - set(posts.columns)
    if missing:
        raise ValueError(f"analyse_images needs these columns: {sorted(missing)}")

    root = config.ROOT_DIR.resolve()
    rows = []
    for post in posts[["post_id", "media_type", "media_path"]].itertuples(index=False):
        row = post._asdict()
        relative = "" if pd.isna(post.media_path) else str(post.media_path).strip()
        path = (root / relative).resolve()

        if post.media_type != "image":
            row.update(image_status="not_image",
                       error_message="Skipped: not an image post")
        elif not relative or not path.is_relative_to(root):
            row.update(image_status="invalid_path",
                       error_message="media_path is empty or outside the project")
        else:
            row.update(analyse_image(path))
        rows.append(row)

    results = pd.DataFrame(rows, columns=RESULT_COLUMNS, index=posts.index)
    for column in ("palette", "palette_shares"):  # always a list
        results[column] = results[column].apply(
            lambda value: value if isinstance(value, list) else []
        )
    return results