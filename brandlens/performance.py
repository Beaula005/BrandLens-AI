
"""Performance analytics and baseline ML prediction for BrandLens-AI.

Important:
- All EcoSip engagement data is synthetic.
- Predictions are experimental and are not real-world performance guarantees.
- The model is evaluated against a simple mean baseline.
"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = [
    "caption_length",
    "hashtag_count",
    "weekday",
    "month",
]

CATEGORICAL_FEATURES = [
    "platform",
    "media_type",
]

TARGET = "engagement_rate"


def _prepare_features(posts):
    """Build model features without using future engagement outcomes."""

    frame = posts.copy()

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")

    frame["caption_length"] = (
        frame["caption"].fillna("").astype(str).str.len()
    )

    frame["hashtag_count"] = (
        frame["hashtags"].fillna("").astype(str)
        .str.findall(r"#\w+").str.len()
    )

    frame["weekday"] = frame["date"].dt.day_of_week
    frame["month"] = frame["date"].dt.month

    frame["engagements"] = (
        frame["likes"].fillna(0)
        + frame["comments"].fillna(0)
        + frame["shares"].fillna(0)
        + frame["saves"].fillna(0)
    )

    frame[TARGET] = np.where(
        frame["reach"] > 0,
        frame["engagements"] / frame["reach"] * 100,
        np.nan,
    )

    return frame


def _engagement_summary(frame):
    """Calculate overall engagement statistics."""

    valid = frame[frame[TARGET].notna()]

    if valid.empty:
        return {
            "posts_analysed": 0,
            "mean_engagement_rate": None,
            "median_engagement_rate": None,
            "total_reach": 0,
            "total_engagements": 0,
        }

    return {
        "posts_analysed": int(len(valid)),
        "mean_engagement_rate": round(
            float(valid[TARGET].mean()), 3
        ),
        "median_engagement_rate": round(
            float(valid[TARGET].median()), 3
        ),
        "total_reach": int(valid["reach"].sum()),
        "total_engagements": int(valid["engagements"].sum()),
    }


def _group_performance(frame, column):
    """Calculate performance grouped by a category."""

    valid = frame[frame[TARGET].notna()]

    if valid.empty:
        return []

    grouped = (
        valid.groupby(column, dropna=False)
        .agg(
            posts=("post_id", "count"),
            average_reach=("reach", "mean"),
            total_engagements=("engagements", "sum"),
            average_engagement_rate=(TARGET, "mean"),
            median_engagement_rate=(TARGET, "median"),
        )
        .reset_index()
    )

    results = []

    for _, row in grouped.iterrows():
        results.append(
            {
                "category": str(row[column]),
                "posts": int(row["posts"]),
                "average_reach": round(
                    float(row["average_reach"]), 2
                ),
                "total_engagements": int(
                    row["total_engagements"]
                ),
                "average_engagement_rate": round(
                    float(row["average_engagement_rate"]), 3
                ),
                "median_engagement_rate": round(
                    float(row["median_engagement_rate"]), 3
                ),
            }
        )

    return sorted(
        results,
        key=lambda item: item["average_engagement_rate"],
        reverse=True,
    )


def _engagement_distribution(frame):
    """Return simple engagement-rate ranges."""

    valid = frame[TARGET].dropna()

    if valid.empty:
        return {
            "low_below_2_percent": 0,
            "moderate_2_to_5_percent": 0,
            "high_above_5_percent": 0,
        }

    return {
        "low_below_2_percent": int((valid < 2).sum()),
        "moderate_2_to_5_percent": int(
            ((valid >= 2) & (valid <= 5)).sum()
        ),
        "high_above_5_percent": int((valid > 5).sum()),
    }


def _pattern_insights(frame):
    """Create descriptive insights from observed synthetic data."""

    insights = []

    platform_results = _group_performance(frame, "platform")
    media_results = _group_performance(frame, "media_type")

    if platform_results:
        best = platform_results[0]
        insights.append(
            {
                "type": "platform",
                "finding": (
                    f"{best['category']} has the highest observed "
                    "average engagement rate in this dataset."
                ),
                "evidence": best,
            }
        )

    if media_results:
        best = media_results[0]
        insights.append(
            {
                "type": "media_format",
                "finding": (
                    f"{best['category']} has the highest observed "
                    "average engagement rate in this dataset."
                ),
                "evidence": best,
            }
        )

    return insights


def _train_prediction_model(frame):
    """Train and evaluate a Random Forest against a mean baseline."""

    usable = frame.dropna(
        subset=[TARGET] + NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ).copy()

    if len(usable) < 20:
        return {
            "status": "insufficient_data",
            "message": (
                "At least 20 valid posts are required for this "
                "experimental train/test evaluation."
            ),
        }

    X = usable[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = usable[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=5,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    baseline_prediction = np.full(
        shape=len(y_test),
        fill_value=float(y_train.mean()),
    )

    model_mae = mean_absolute_error(y_test, predictions)
    baseline_mae = mean_absolute_error(
        y_test,
        baseline_prediction,
    )

    model_r2 = r2_score(y_test, predictions)
    baseline_r2 = r2_score(
        y_test,
        baseline_prediction,
    )

    trained_forest = model.named_steps["regressor"]

    transformed_names = (
        model.named_steps["preprocessor"].get_feature_names_out()
    )

    importance = sorted(
        [
            {
                "feature": str(name),
                "importance": round(float(score), 5),
            }
            for name, score in zip(
                transformed_names,
                trained_forest.feature_importances_,
            )
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    return {
        "status": "completed",
        "model": "RandomForestRegressor",
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "target": TARGET,
        "target_unit": "percentage",
        "metrics": {
            "model_mae": round(float(model_mae), 4),
            "baseline_mae": round(float(baseline_mae), 4),
            "model_r2": round(float(model_r2), 4),
            "baseline_r2": round(float(baseline_r2), 4),
        },
        "baseline_comparison": (
            "Model MAE is lower than baseline MAE."
            if model_mae < baseline_mae
            else "Model did not outperform the mean baseline on MAE."
        ),
        "feature_importance": importance[:10],
        "limitations": [
            "The dataset is synthetic and represents a fictional brand.",
            "The random train/test split is not a chronological validation.",
            "The model has not been validated on real campaign outcomes.",
            "Predictions are experimental estimates, not guarantees.",
        ],
    }


def analyse_performance(posts):
    """Run the complete performance analytics pipeline."""

    if posts.empty:
        return {
            "status": "empty",
            "message": "No posts were supplied.",
        }

    required_columns = {
        "post_id",
        "date",
        "platform",
        "caption",
        "hashtags",
        "media_type",
        "reach",
        "likes",
        "comments",
        "shares",
        "saves",
    }

    missing = required_columns - set(posts.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    frame = _prepare_features(posts)

    summary = _engagement_summary(frame)

    platform_performance = _group_performance(
        frame,
        "platform",
    )

    format_performance = _group_performance(
        frame,
        "media_type",
    )

    monthly_performance = _group_performance(
        frame.assign(
            month_label=frame["date"].dt.strftime("%Y-%m")
        ),
        "month_label",
    )

    return {
        "status": "completed",
        "data_source": "SYNTHETIC",
        "brand": "EcoSip",
        "summary": summary,
        "platform_performance": platform_performance,
        "format_performance": format_performance,
        "monthly_performance": monthly_performance,
        "engagement_distribution": _engagement_distribution(
            frame
        ),
        "pattern_insights": _pattern_insights(frame),
        "prediction": _train_prediction_model(frame),
        "methodology": {
            "engagement_rate": (
                "(likes + comments + shares + saves) / reach * 100"
            ),
            "prediction_features": (
                NUMERIC_FEATURES + CATEGORICAL_FEATURES
            ),
            "prediction_target": TARGET,
            "baseline": "Mean engagement rate of training data",
        },
        "notice": (
            "All posts and engagement values are synthetic. "
            "Observed patterns and model metrics are illustrative "
            "and must not be interpreted as real-world campaign evidence."
        ),
    }
