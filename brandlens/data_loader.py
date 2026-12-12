"""Load and validate the SYNTHETIC EcoSip posts.

Only config.POSTS_CSV is read. The labels file (the answer key) is never
loaded here, and the CSV is never modified.
"""

import pandas as pd

from brandlens import config

MEDIA_TYPES = ["image", "video"]
ENGAGEMENT_COLUMNS = ["reach", "likes", "comments", "shares", "saves"]
TEXT_COLUMNS = [c for c in config.POST_COLUMNS if c not in ENGAGEMENT_COLUMNS]
MAX_IDS_SHOWN = 5


class DataValidationError(ValueError):
    """Raised when the posts data cannot be used."""


def _describe_rows(df, mask):
    """Name the failing rows by CSV line number and post_id."""
    # Line 1 is the header, so DataFrame row 0 is line 2
    rows = [
        f"line {index + 2} ({df.at[index, 'post_id'] or 'no id'})"
        for index in df.index[mask][:MAX_IDS_SHOWN]
    ]
    extra = int(mask.sum()) - len(rows)
    return ", ".join(rows) + (f" and {extra} more" if extra > 0 else "")


def validate_posts(df):
    """Check raw text data and return a typed copy.

    All problems found are reported together in one DataValidationError.
    """
    if list(df.columns) != config.POST_COLUMNS:
        missing = [c for c in config.POST_COLUMNS if c not in df.columns]
        unexpected = [c for c in df.columns if c not in config.POST_COLUMNS]
        raise DataValidationError(
            "Columns do not match config.POST_COLUMNS. "
            f"Missing: {missing or 'none'}. Unexpected: {unexpected or 'none'}. "
            "If both are 'none', the column order is wrong."
        )
    if df.empty:
        raise DataValidationError("The posts file has a header but no rows.")

    clean = df.reset_index(drop=True).fillna("").astype(str)
    clean = clean.apply(lambda column: column.str.strip())
    problems = []

    def check(mask, message):
        if mask.any():
            problems.append(f"{message}: {_describe_rows(clean, mask)}")

    for column in config.POST_COLUMNS:
        check(clean[column] == "", f"Missing value in '{column}'")

    ids = clean["post_id"]
    check((ids != "") & ids.duplicated(keep=False), "Duplicate post_id")

    for column, allowed in (
        ("platform", config.PLATFORMS),
        ("media_type", MEDIA_TYPES),
        ("data_source", [config.SYNTHETIC_LABEL]),
    ):
        check(
            (clean[column] != "") & ~clean[column].isin(allowed),
            f"Invalid '{column}' (allowed: {', '.join(allowed)})",
        )

    dates = pd.to_datetime(clean["date"], format="%Y-%m-%d", errors="coerce")
    check((clean["date"] != "") & dates.isna(), "Invalid date (use YYYY-MM-DD)")

    numbers = {}
    for column in ENGAGEMENT_COLUMNS:
        values = pd.to_numeric(clean[column], errors="coerce")
        # Valid: a whole number from 0 up to 10**12 (this also rejects "inf")
        valid = values.between(0, 10**12) & (values % 1 == 0)
        check(
            (clean[column] != "") & ~valid,
            f"Invalid '{column}' (must be a whole number, 0 or more)",
        )
        numbers[column] = values.where(valid)

    check(numbers["reach"] == 0, "'reach' must be greater than 0")
    check(numbers["likes"] > numbers["reach"], "'likes' is larger than 'reach'")

    if problems:
        raise DataValidationError(
            "Invalid posts data:\n- " + "\n- ".join(problems)
        )

    clean["date"] = dates
    for column in ENGAGEMENT_COLUMNS:
        clean[column] = numbers[column].astype("int64")
    return clean


def load_posts():
    """Read config.POSTS_CSV and return a validated DataFrame."""
    path = config.POSTS_CSV
    if not path.is_file():
        raise FileNotFoundError(
            f"Posts file not found: {path}\n"
            "Create it with: python scripts/generate_data.py"
        )
    try:
        raw = pd.read_csv(
            path, dtype=str, keep_default_na=False, index_col=False, encoding="utf-8"
        )
    except pd.errors.EmptyDataError as error:
        raise DataValidationError(f"Posts file is empty: {path}") from error
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DataValidationError(f"Could not read {path}: {error}") from error

    return validate_posts(raw)