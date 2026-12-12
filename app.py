"""BrandLens-AI: minimal dashboard preview.

Run with: streamlit run app.py
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from brandlens import config
from brandlens.data_loader import load_posts
from brandlens.text_analysis import analyse_text
from brandlens.video_analysis import analyse_videos
from brandlens.vision_analysis import analyse_images

PREVIEW_ROWS = 10


# Cache results so that clicking around does not repeat the analysis
@st.cache_data(show_spinner="Loading posts...")
def cached_posts():
    return load_posts()


@st.cache_data(show_spinner="Analysing text...")
def cached_text(posts):
    return analyse_text(posts)


@st.cache_data(show_spinner="Analysing images...")
def cached_images(posts):
    return analyse_images(posts)


@st.cache_data(show_spinner="Analysing videos...")
def cached_videos(posts):
    return analyse_videos(posts)


def run_safely(label, function, posts):
    """Run one analysis. If it fails, show why and keep the app working."""
    try:
        return function(posts)
    except Exception as error:  # the dashboard must not crash
        st.error(f"{label} analysis failed: {type(error).__name__}: {error}")
        return None


def status_chart(results, column, title):
    """Bar chart of the status values returned by an analysis."""
    counts = results[column].value_counts().rename_axis("status").reset_index(name="posts")
    figure = px.bar(counts, x="status", y="posts", text="posts", title=title)
    st.plotly_chart(figure)


def show_table(table):
    """Show the first rows, turning lists into readable text."""
    preview = table.head(PREVIEW_ROWS).copy()
    for column in preview.columns:
        if preview[column].map(lambda v: isinstance(v, list)).any():
            preview[column] = preview[column].map(
                lambda v: ", ".join(str(item) for item in v)
            )
    st.dataframe(preview, hide_index=True)


def main():
    st.set_page_config(page_title="BrandLens-AI", layout="wide")
    st.title("BrandLens-AI")
    st.caption(f"{config.BRAND_NAME}: {config.BRAND_DESCRIPTION}")
    st.warning(
        "SYNTHETIC DATA. EcoSip is a fictional brand. All posts, images, videos "
        "and engagement numbers are computer-generated and do not describe any "
        "real audience."
    )

    if st.sidebar.button("Reload data and re-run analysis"):
        st.cache_data.clear()

    try:
        posts = cached_posts()
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Could not load posts.\n\n{error}")
        st.stop()

    text = run_safely("Text", cached_text, posts)
    images = run_safely("Image", cached_images, posts)
    videos = run_safely("Video", cached_videos, posts)

    st.subheader("Dataset")
    columns = st.columns(4)
    columns[0].metric("Posts", len(posts))
    columns[1].metric("Image posts", int((posts.media_type == "image").sum()))
    columns[2].metric("Video posts", int((posts.media_type == "video").sum()))
    columns[3].metric("Platforms", posts.platform.nunique())

    st.subheader("Engagement totals (SYNTHETIC)")
    columns = st.columns(5)
    for column, name in zip(columns, ["reach", "likes", "comments", "shares", "saves"]):
        column.metric(name.title(), f"{int(posts[name].sum()):,}")

    st.subheader("Analysis status")
    left, right = st.columns(2)
    with left:
        if images is not None:
            status_chart(images, "image_status", "Image analysis")
    with right:
        if videos is not None:
            status_chart(videos, "video_status", "Video analysis")
    st.caption(
        "not_image and not_video are expected: each analyser skips the other "
        "media type."
    )

    st.subheader(f"Preview (first {PREVIEW_ROWS} posts)")
    posts_tab, text_tab, image_tab, video_tab = st.tabs(
        ["Posts", "Text", "Images", "Videos"]
    )
    with posts_tab:
        table = posts[[
            "post_id", "date", "platform", "media_type", "caption", "hashtags",
            "reach", "likes", "data_source",
        ]].copy()
        table["date"] = pd.to_datetime(table["date"]).dt.date
        show_table(table)
    with text_tab:
        if text is not None:
            show_table(text[[
                "post_id", "sentiment_label", "sentiment_score", "keywords",
                "tone_words_found", "primary_audience", "cta_found",
            ]])
            st.caption(
                "Sentiment is positive or negative wording, not brand tone. "
                "Audience is matched from keywords, not measured from real people."
            )
    with image_tab:
        if images is not None:
            show_table(images.loc[images.image_status != "not_image", [
                "post_id", "image_status", "dominant_colour", "palette",
                "mean_brightness", "mean_saturation", "error_message",
            ]])
            st.caption("Pixel colours and statistics only. No object detection.")
    with video_tab:
        if videos is not None:
            show_table(videos.loc[videos.video_status != "not_video", [
                "post_id", "video_status", "duration_seconds", "sampled_frames",
                "dominant_colour", "scene_change_count", "error_message",
            ]])
            st.caption(
                "Sampled frames only. No audio analysis, object recognition or "
                "scene understanding."
            )


if __name__ == "__main__":
    main()