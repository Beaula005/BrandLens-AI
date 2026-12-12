"""Frame-sampling video analysis: timing, colour statistics and scene changes.

Only pixels are measured. There is NO audio analysis, object recognition,
action recognition or understanding of what a scene means. The labels file
and declared_objects are never used.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from brandlens import config
from brandlens.vision_analysis import extract_palette, image_statistics

SAMPLE_SECONDS = 0.5           # look at one frame every half second
MAX_SAMPLES = 120              # long videos are sampled less often
FRAME_SIZE = (64, 64)          # small copies keep CPU and memory use low
# Mean RGB difference (0 to 1) between samples that counts as a scene change
SCENE_CHANGE_THRESHOLD = 0.25

FRAME_STATS = ["mean_brightness", "contrast", "mean_saturation"]
NUMBER_COLUMNS = [
    "duration_seconds", "fps", "total_frames", "sampled_frames",
    *FRAME_STATS, "scene_change_count", "max_frame_difference",
]
LIST_COLUMNS = ["palette", "palette_shares", "scene_change_times"]
RESULT_COLUMNS = [
    "post_id", "media_type", "media_path", "video_status", "error_message",
    "dominant_colour", *NUMBER_COLUMNS, *LIST_COLUMNS,
]


def frame_difference(first: np.ndarray, second: np.ndarray) -> float:
    """Mean absolute pixel difference: 0 means identical, 1 means opposite."""
    return float(cv2.absdiff(first, second).mean() / 255)


def _read_video(path: Path) -> dict:
    """Stream through a video, keeping only small sampled frames."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Could not open video (damaged or unsupported codec)")

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video does not report a valid frame rate")

        reported = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        reported = int(reported) if np.isfinite(reported) and reported > 0 else 0
        step = max(1, round(fps * SAMPLE_SECONDS), -(-reported // MAX_SAMPLES))

        total = 0
        frames, stats, times, differences = [], [], [], []
        # grab() moves to the next frame; retrieve() converts only the ones we need
        while capture.grab():
            if total % step == 0 and len(frames) < MAX_SAMPLES:
                ok, frame = capture.retrieve()
                if ok:
                    small = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                    if frames:
                        differences.append(frame_difference(frames[-1], rgb))
                    frames.append(rgb)
                    stats.append(image_statistics(rgb))
                    times.append(round(total / fps, 2))
            total += 1
    finally:
        capture.release()

    if not frames:
        raise ValueError("No frames could be decoded")

    # One palette from all sampled frames together
    colours, shares = extract_palette(np.concatenate(frames))
    # times[0] has no earlier frame, so differences line up with times[1:]
    changes = [
        time for time, value in zip(times[1:], differences)
        if value > SCENE_CHANGE_THRESHOLD
    ]
    warning = ""
    if reported and total < 0.9 * reported:
        warning = f"Warning: decoded {total} of {reported} reported frames"

    return {
        "error_message": warning,
        # Estimate: decoded frames / FPS. It may differ from the container's
        # own duration, for example with variable frame rates or damaged files.
        "duration_seconds": round(total / fps, 2),
        "fps": round(float(fps), 2),
        "total_frames": total,
        "sampled_frames": len(frames),
        **{name: round(float(np.mean([s[name] for s in stats])), 4)
           for name in FRAME_STATS},
        "dominant_colour": colours[0],
        "palette": colours,
        "palette_shares": shares,
        "scene_change_count": len(changes),
        "scene_change_times": changes,
        "max_frame_difference": round(max(differences, default=0.0), 4),
    }


def analyse_video(path: str | Path) -> dict:
    """Analyse one video file. Failures are reported, not raised."""
    path = Path(path)
    if not path.is_file():
        return {"video_status": "missing_file",
                "error_message": f"File not found: {path}"}
    try:
        return {"video_status": "ok", **_read_video(path)}
    except (OSError, ValueError, cv2.error) as error:
        return {"video_status": "unreadable", "error_message": f"{path}: {error}"}
    except Exception as error:  # last resort: one bad file must not stop the run
        return {
            "video_status": "unreadable",
            "error_message": f"{path}: unexpected {type(error).__name__}: {error}",
        }


def analyse_videos(posts: pd.DataFrame) -> pd.DataFrame:
    """Return one row per post, in the same order. posts is not changed."""
    missing = {"post_id", "media_type", "media_path"} - set(posts.columns)
    if missing:
        raise ValueError(f"analyse_videos needs these columns: {sorted(missing)}")

    root = config.ROOT_DIR.resolve()
    rows = []
    for post in posts[["post_id", "media_type", "media_path"]].itertuples(index=False):
        row = post._asdict()
        relative = "" if pd.isna(post.media_path) else str(post.media_path).strip()
        path = (root / relative).resolve()

        if post.media_type != "video":
            row.update(video_status="not_video",
                       error_message="Skipped: not a video post")
        elif not relative or not path.is_relative_to(root):
            row.update(video_status="invalid_path",
                       error_message="media_path is empty or outside the project")
        else:
            row.update(analyse_video(path))
        rows.append(row)

    results = pd.DataFrame(rows, columns=RESULT_COLUMNS, index=posts.index)
    for column in NUMBER_COLUMNS:
        results[column] = pd.to_numeric(results[column])
    for column in LIST_COLUMNS:  # always a list
        results[column] = results[column].apply(
            lambda value: value if isinstance(value, list) else []
        )
    return results