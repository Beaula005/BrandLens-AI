
"""Tests for BrandLens-AI performance analytics."""

import json

import pandas as pd
import pytest

from brandlens.data_loader import load_posts
from brandlens.performance import analyse_performance


@pytest.fixture
def posts():
    """Load the project's synthetic historical posts."""
    return load_posts()


def test_performance_analysis_completes(posts):
    result = analyse_performance(posts)

    assert result["status"] == "completed"
    assert result["data_source"] == "SYNTHETIC"
    assert result["summary"]["posts_analysed"] == 100


def test_engagement_summary_is_valid(posts):
    result = analyse_performance(posts)
    summary = result["summary"]

    assert summary["total_reach"] > 0
    assert summary["total_engagements"] > 0
    assert 0 <= summary["mean_engagement_rate"]


def test_all_platforms_are_analysed(posts):
    result = analyse_performance(posts)

    platforms = {
        item["category"]
        for item in result["platform_performance"]
    }

    assert platforms == {"Instagram", "Facebook", "LinkedIn"}


def test_media_formats_are_analysed(posts):
    result = analyse_performance(posts)

    formats = {
        item["category"]
        for item in result["format_performance"]
    }

    assert formats == {"image", "video"}


def test_engagement_distribution_counts_all_posts(posts):
    result = analyse_performance(posts)

    distribution = result["engagement_distribution"]

    total = sum(distribution.values())

    assert total == 100


def test_prediction_model_completes(posts):
    result = analyse_performance(posts)

    prediction = result["prediction"]

    assert prediction["status"] == "completed"
    assert prediction["model"] == "RandomForestRegressor"
    assert prediction["training_rows"] > 0
    assert prediction["testing_rows"] > 0


def test_prediction_metrics_are_finite(posts):
    result = analyse_performance(posts)

    metrics = result["prediction"]["metrics"]

    for value in metrics.values():
        assert pd.notna(value)


def test_prediction_has_baseline_comparison(posts):
    result = analyse_performance(posts)

    prediction = result["prediction"]

    assert prediction["baseline_comparison"]
    assert prediction["feature_importance"]


def test_result_is_json_serializable(posts):
    result = analyse_performance(posts)

    serialized = json.dumps(result, allow_nan=False)

    assert serialized
    assert "SYNTHETIC" in serialized


def test_empty_dataframe():
    result = analyse_performance(pd.DataFrame())

    assert result["status"] == "empty"


def test_missing_columns_raise_error():
    incomplete = pd.DataFrame(
        {
            "post_id": ["ES001"],
            "platform": ["Instagram"],
        }
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        analyse_performance(incomplete)
