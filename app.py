
"""BrandLens-AI: Multimodal Brand Intelligence Dashboard.

EcoSip and all historical posts, media and engagement values are synthetic.
"""

import streamlit as st
import pandas as pd
import plotly.express as px

from brandlens import config
from brandlens.data_loader import load_posts
from brandlens.text_analysis import analyse_text
from brandlens.vision_analysis import analyse_images
from brandlens.video_analysis import analyse_videos
from brandlens.brand_dna import build_brand_dna
from brandlens.consistency import analyse_consistency
from brandlens.novelty import analyse_novelty
from brandlens.performance import analyse_performance
from brandlens.generator import generate_content_package


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="BrandLens AI",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    max-width: 1500px;
}

.hero {
    padding: 30px;
    border-radius: 16px;
    background: linear-gradient(120deg, #10251d, #245b43);
    color: white;
    margin-bottom: 22px;
}

.hero h1 {
    color: white;
    font-size: 2.4rem;
    margin-bottom: 8px;
}

.hero p {
    color: #d6eadc;
    font-size: 1rem;
}

div[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    padding: 15px;
    border-radius: 12px;
}

.section-caption {
    color: #9aa5a0;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <h1>BrandLens AI</h1>
    <p>Multimodal Social Media Content & Brand Intelligence Platform</p>
    <p>Understand your brand. Detect inconsistencies. Discover opportunities.</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "SYNTHETIC DATA: EcoSip is a fictional brand. All posts, images, "
    "videos and engagement values are computer-generated."
)


# =========================================================
# CACHED DATA AND ANALYSIS FUNCTIONS
# =========================================================

@st.cache_data(show_spinner="Loading synthetic dataset...")
def get_posts():
    return load_posts()


@st.cache_data(show_spinner="Analysing text...")
def get_text(posts):
    return analyse_text(posts)


@st.cache_data(show_spinner="Analysing images...")
def get_images(posts):
    return analyse_images(posts)


@st.cache_data(show_spinner="Analysing videos...")
def get_videos(posts):
    return analyse_videos(posts)


@st.cache_data(show_spinner="Building Brand DNA...")
def get_dna(posts, text, images, videos):
    return build_brand_dna(posts, text, images, videos)


@st.cache_data(show_spinner="Calculating brand consistency...")
def get_consistency(posts, text, images, videos):
    return analyse_consistency(posts, text, images, videos)


@st.cache_data(show_spinner="Checking content novelty...")
def get_novelty(posts):
    return analyse_novelty(posts)


@st.cache_data(show_spinner="Analysing performance...")
def get_performance(posts):
    return analyse_performance(posts)


@st.cache_data(show_spinner="Generating content ideas...")
def get_content(posts, text, dna):
    return generate_content_package(posts, text, dna)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def group_dataframe(rows, label_name):
    """Convert grouped analysis output into a consistent DataFrame."""

    frame = pd.DataFrame(rows)

    if frame.empty:
        return frame

    if label_name not in frame.columns and "category" in frame.columns:
        frame = frame.rename(columns={"category": label_name})

    return frame


def safe_metric(value, suffix=""):
    """Format numeric dashboard metrics safely."""

    try:
        return f"{float(value):,.2f}{suffix}"
    except (TypeError, ValueError):
        return "N/A"


def show_dataframe(frame):
    """Display a DataFrame safely."""

    if frame is None or frame.empty:
        st.info("No records available.")
        return

    st.dataframe(
        frame,
        use_container_width=True,
        hide_index=True,
    )


def show_bar_chart(frame, x, y, title, color=None):
    """Display a bar chart only when required columns exist."""

    if frame.empty or x not in frame.columns or y not in frame.columns:
        st.info(f"Chart unavailable: required data for {title} is missing.")
        return

    fig = px.bar(
        frame,
        x=x,
        y=y,
        color=color if color in frame.columns else None,
        title=title,
        text=y,
    )

    st.plotly_chart(fig, use_container_width=True)


def show_download(frame, filename, label):
    """Provide CSV download."""

    csv_data = frame.to_csv(index=False).encode("utf-8")

    st.download_button(
        label=label,
        data=csv_data,
        file_name=filename,
        mime="text/csv",
    )


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("BRANDLENS AI")
st.sidebar.caption("Brand Intelligence Workspace")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Brand DNA",
        "Brand Consistency",
        "Content Novelty",
        "Performance Intelligence",
        "Content Studio",
        "Campaign Lab",
        "Media Intelligence",
    ],
)

st.sidebar.divider()

if st.sidebar.button("Reload All Analysis", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

st.sidebar.caption("Version 1.0 | Synthetic Dataset")


# =========================================================
# LOAD ALL MODULES
# =========================================================

try:
    posts = get_posts()

    with st.spinner("Running BrandLens intelligence engines..."):

        text_results = get_text(posts)
        image_results = get_images(posts)
        video_results = get_videos(posts)

        dna = get_dna(
            posts,
            text_results,
            image_results,
            video_results,
        )

        consistency = get_consistency(
            posts,
            text_results,
            image_results,
            video_results,
        )

        novelty = get_novelty(posts)
        performance = get_performance(posts)

        content = get_content(
            posts,
            text_results,
            dna,
        )

except Exception as error:
    st.error(
        f"Dashboard loading failed: {type(error).__name__}: {error}"
    )
    st.stop()


# =========================================================
# PAGE 1: EXECUTIVE OVERVIEW
# =========================================================

if page == "Overview":

    st.title("Executive Overview")
    st.caption("A complete snapshot of the EcoSip brand dataset.")

    summary = performance["summary"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Posts", summary["posts_analysed"])
    col2.metric("Total Reach", f'{summary["total_reach"]:,}')
    col3.metric("Total Engagements", f'{summary["total_engagements"]:,}')
    col4.metric(
        "Average Engagement Rate",
        safe_metric(summary["mean_engagement_rate"], "%"),
    )

    st.divider()

    st.subheader("Platform Performance")

    platform_data = group_dataframe(
        performance["platform_performance"],
        "platform",
    )

    show_bar_chart(
        platform_data,
        "platform",
        "average_engagement_rate",
        "Average Engagement Rate by Platform",
        "platform",
    )

    st.subheader("Content Format Performance")

    format_data = group_dataframe(
        performance["format_performance"],
        "media_type",
    )

    if not format_data.empty and {
        "media_type", "average_engagement_rate"
    }.issubset(format_data.columns):

        fig = px.pie(
            format_data,
            names="media_type",
            values="average_engagement_rate",
            hole=0.5,
            title="Average Engagement Rate by Content Format",
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Recent Posts")

    recent_posts = posts[
        [
            "post_id",
            "date",
            "platform",
            "media_type",
            "caption",
            "reach",
            "likes",
            "data_source",
        ]
    ].head(10).copy()

    show_dataframe(recent_posts)


# =========================================================
# PAGE 2: BRAND DNA
# =========================================================

elif page == "Brand DNA":

    st.title("Brand DNA Intelligence")
    st.caption("Discover the brand's identity from its historical content.")

    profile = dna["declared_profile"]
    text_identity = dna["text_identity"]
    content_identity = dna["content_identity"]

    col1, col2, col3 = st.columns(3)

    col1.metric("Brand", dna["brand"])
    col2.metric("Posts Analysed", dna["posts_supplied"])
    col3.metric("Data Source", dna["data_source"])

    st.divider()

    st.subheader("Declared Brand Identity")

    st.write(
        "**Brand description:**",
        profile.get("description", "Not available"),
    )

    st.write(
        "**Brand colours:**",
        ", ".join(profile.get("colours", [])),
    )

    st.write(
        "**Brand tone:**",
        ", ".join(profile.get("tone_words", [])),
    )

    st.write(
        "**Brand hashtags:**",
        ", ".join(profile.get("hashtags", [])),
    )

    st.divider()

    st.subheader("Observed Text Identity")

    keywords = pd.DataFrame(text_identity.get("keywords", []))

    if not keywords.empty:
        show_bar_chart(
            keywords.head(10),
            "keyword",
            "post_count",
            "Frequently Observed Keywords",
        )

    tones = pd.DataFrame(text_identity.get("tone_words", []))

    if not tones.empty:
        st.subheader("Tone Word Distribution")
        show_dataframe(tones)

    st.divider()

    st.subheader("Content Identity")

    themes = content_identity.get("themes", {})

    if themes:
        theme_data = pd.DataFrame(
            list(themes.items()),
            columns=["Theme", "Post Count"],
        )

        show_bar_chart(
            theme_data,
            "Theme",
            "Post Count",
            "Observed Content Themes",
        )

    st.subheader("Audience Signals")

    audience = dna.get("audience_signals", {})
    audience_counts = audience.get("primary_audience_counts", {})

    if audience_counts:
        audience_data = pd.DataFrame(
            list(audience_counts.items()),
            columns=["Audience", "Post Count"],
        )

        show_bar_chart(
            audience_data,
            "Audience",
            "Post Count",
            "Observed Audience Signals",
        )

    st.info(
        "Brand DNA combines the declared brand profile with patterns "
        "observed in the synthetic dataset. It is not a trained AI model."
    )


# =========================================================
# PAGE 3: BRAND CONSISTENCY
# =========================================================

elif page == "Brand Consistency":

    st.title("Brand Consistency Intelligence")
    st.caption("Identify how consistently each post communicates the brand.")

    summary = consistency["summary"]
    details = consistency["details"]

    col1, col2, col3 = st.columns(3)

    col1.metric("Posts Scored", summary["posts_scored"])
    col2.metric(
        "Average Consistency",
        safe_metric(summary["mean_score"], "/100"),
    )
    col3.metric(
        "Median Score",
        safe_metric(summary["median_score"], "/100"),
    )

    st.divider()

    st.subheader("Consistency Score Distribution")

    distribution = pd.DataFrame(
        list(summary["score_distribution"].items()),
        columns=["Category", "Posts"],
    )

    show_bar_chart(
        distribution,
        "Category",
        "Posts",
        "Brand Consistency Categories",
    )

    st.subheader("Component-wise Consistency")

    components = pd.DataFrame(
        list(summary["component_means"].items()),
        columns=["Component", "Average Score"],
    )

    if not components.empty:
        fig = px.bar(
            components,
            x="Component",
            y="Average Score",
            color="Component",
            range_y=[0, 100],
            title="Average Component Scores",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Individual Post Analysis")

    columns = [
        "post_id",
        "platform",
        "media_type",
        "consistency_score",
        "evidence_coverage",
        "colour_score",
        "tone_score",
        "message_score",
        "hashtag_score",
        "audience_score",
    ]

    available = [c for c in columns if c in details.columns]

    show_dataframe(
        details[available].sort_values(
            "consistency_score",
            ascending=True,
        )
    )

    st.caption(summary["method"])
    st.warning(summary["data_notice"])


# =========================================================
# PAGE 4: CONTENT NOVELTY
# =========================================================

elif page == "Content Novelty":

    st.title("Content Novelty Intelligence")
    st.caption("Detect duplicate content and repeated creative concepts.")

    summary = novelty["summary"]
    details = novelty["details"]
    pairs = novelty["pairs"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Average Novelty",
        safe_metric(summary["mean_novelty_score"], "/100"),
    )

    col2.metric(
        "Exact Duplicate Posts",
        summary["exact_duplicate_posts"],
    )

    col3.metric(
        "Near Duplicate Posts",
        summary["near_duplicate_posts"],
    )

    col4.metric(
        "Repeated Concept Posts",
        summary["repeated_concept_posts"],
    )

    st.divider()

    st.subheader("Novelty Distribution")

    distribution = pd.DataFrame(
        list(summary["novelty_distribution"].items()),
        columns=["Category", "Posts"],
    )

    if not distribution.empty:
        fig = px.pie(
            distribution,
            names="Category",
            values="Posts",
            hole=0.5,
            title="Content Novelty Categories",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Post-level Novelty Scores")

    fig = px.histogram(
        details,
        x="novelty_score",
        nbins=15,
        title="Novelty Score Distribution",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Detected Similar Content Pairs")

    if not pairs.empty:
        show_dataframe(
            pairs.sort_values(
                "combined_similarity",
                ascending=False,
            )
        )
    else:
        st.success("No similar content pairs detected.")

    st.subheader("Post-level Results")

    novelty_columns = [
        "post_id",
        "media_type",
        "novelty_score",
        "max_similarity",
        "exact_duplicate",
        "near_duplicate",
        "repeated_concept",
        "novelty_category",
    ]

    available = [
        c for c in novelty_columns if c in details.columns
    ]

    show_dataframe(
        details[available].sort_values("novelty_score")
    )

    st.warning(
        "Similarity scores use text and perceptual image/video features. "
        "They do not prove semantic originality."
    )


# =========================================================
# PAGE 5: PERFORMANCE INTELLIGENCE
# =========================================================

elif page == "Performance Intelligence":

    st.title("Performance Intelligence")
    st.caption("Explore engagement patterns and experimental predictions.")

    summary = performance["summary"]
    prediction = performance["prediction"]

    st.subheader("Engagement Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean Engagement Rate",
        safe_metric(summary["mean_engagement_rate"], "%"),
    )

    col2.metric(
        "Median Engagement Rate",
        safe_metric(summary["median_engagement_rate"], "%"),
    )

    col3.metric("Total Reach", f'{summary["total_reach"]:,}')

    st.divider()

    st.subheader("Monthly Engagement Trend")

    monthly = group_dataframe(
        performance["monthly_performance"],
        "month",
    )

    if not monthly.empty and {
        "month", "average_engagement_rate"
    }.issubset(monthly.columns):

        monthly = monthly.sort_values("month")

        fig = px.line(
            monthly,
            x="month",
            y="average_engagement_rate",
            markers=True,
            title="Monthly Average Engagement Rate",
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Monthly engagement trend is not available.")

    st.subheader("Platform Comparison")

    platform_data = group_dataframe(
        performance["platform_performance"],
        "platform",
    )

    show_dataframe(platform_data)

    st.subheader("Format Comparison")

    format_data = group_dataframe(
        performance["format_performance"],
        "media_type",
    )

    show_dataframe(format_data)

    st.divider()

    st.subheader("Observed Performance Patterns")

    for insight in performance.get("pattern_insights", []):
        if isinstance(insight, dict):
            st.write(
                insight.get("description")
                or insight.get("insight")
                or str(insight)
            )
        else:
            st.write(f"• {insight}")

    st.divider()

    st.subheader("Experimental Engagement Prediction")

    st.write("**Model:**", prediction.get("model", "Not available"))
    st.write("**Status:**", prediction.get("status", "Not available"))

    metrics = prediction.get("metrics", {})

    col1, col2, col3 = st.columns(3)

    col1.metric("Model MAE", safe_metric(metrics.get("model_mae")))
    col2.metric("Baseline MAE", safe_metric(metrics.get("baseline_mae")))
    col3.metric("Model R²", safe_metric(metrics.get("model_r2")))

    st.write(prediction.get("baseline_comparison", ""))

    importance = pd.DataFrame(
        prediction.get("feature_importance", [])
    )

    if not importance.empty and {
        "feature", "importance"
    }.issubset(importance.columns):

        st.subheader("Model Feature Importance")

        fig = px.bar(
            importance.head(10),
            x="importance",
            y="feature",
            orientation="h",
            title="Top Predictive Features",
        )

        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Prediction Methodology and Limitations"):
        st.json(prediction)

    st.warning(
        "Prediction is experimental. The dataset is synthetic, the test "
        "split is random, and results are not validated against real "
        "campaign outcomes."
    )


# =========================================================
# PAGE 6: CONTENT STUDIO
# =========================================================

elif page == "Content Studio":

    st.title("AI Content Studio")
    st.caption("Platform-specific content suggestions based on Brand DNA.")

    platform_content = pd.DataFrame(
        content["platform_content"]
    )

    if not platform_content.empty:

        selected_platform = st.selectbox(
            "Choose Social Media Platform",
            ["Instagram", "Facebook", "LinkedIn"],
        )

        filtered = platform_content[
            platform_content["platform"] == selected_platform
        ]

        if filtered.empty:
            st.info("No content suggestions available.")

        for _, item in filtered.iterrows():

            with st.container(border=True):

                st.subheader(item["theme"])

                st.caption(
                    f'{item["audience_label"]} | '
                    f'{item["recommended_format"]}'
                )

                st.write("**Suggested Caption**")
                st.write(item["caption"])

                st.write("**Hashtags**")
                st.write(" ".join(item["hashtags"]))

                st.write("**Call to Action**")
                st.write(item["cta"])

                st.write(
                    "**Tone Direction:**",
                    item["tone_direction"],
                )

                st.caption(
                    f'Generation method: {item["generation_method"]}'
                )

    st.divider()

    st.info(content["generation_notice"])

    show_download(
        platform_content,
        "brandlens_platform_content.csv",
        "Download Platform Content CSV",
    )


# =========================================================
# PAGE 7: CAMPAIGN LAB
# =========================================================

elif page == "Campaign Lab":

    st.title("Campaign Intelligence Lab")
    st.caption("Explore new campaign ideas while preserving brand identity.")

    campaigns = pd.DataFrame(
        content["campaign_concepts"]
    )

    st.metric("Campaign Concepts Generated", len(campaigns))

    st.divider()

    for _, campaign in campaigns.iterrows():

        with st.expander(
            f'{campaign["campaign_id"]} | {campaign["name"]}',
            expanded=False,
        ):

            st.write(
                "**Target Audience:**",
                campaign["audience_label"],
            )

            st.write(
                "**Recommended Format:**",
                campaign["format"],
            )

            st.write(
                "**Objective:**",
                campaign["objective"],
            )

            st.subheader("Creative Direction")

            st.write("**Hook:**", campaign["hook"])
            st.write("**Core Message:**", campaign["core_message"])

            st.write(
                "**Call to Action:**",
                campaign["call_to_action"],
            )

            st.subheader("Brand Alignment")

            st.write(campaign["brand_alignment"])

            st.write(
                "**Observed Topics:**",
                ", ".join(campaign["observed_topics"]),
            )

            st.caption(
                f'Generation method: {campaign["generation_method"]}'
            )

    st.divider()

    show_download(
        campaigns,
        "brandlens_campaign_concepts.csv",
        "Download 10 Campaign Concepts",
    )

    st.info(
        "These are template-based campaign proposals for the fictional "
        "EcoSip brand, not outputs from an external LLM. Video concepts "
        "are storyboards, not rendered videos."
    )


# =========================================================
# PAGE 8: MEDIA INTELLIGENCE
# =========================================================

elif page == "Media Intelligence":

    st.title("Multimodal Media Intelligence")
    st.caption("Image and video analysis using computer vision.")

    image_rows = image_results[
        image_results["image_status"] == "ok"
    ]

    video_rows = video_results[
        video_results["video_status"] == "ok"
    ]

    col1, col2 = st.columns(2)

    col1.metric("Images Analysed", len(image_rows))
    col2.metric("Videos Analysed", len(video_rows))

    st.divider()

    st.subheader("Image Analysis")

    if not image_rows.empty:

        image_columns = [
            "post_id",
            "dominant_colour",
            "mean_brightness",
            "contrast",
            "mean_saturation",
            "colourfulness",
            "edge_density",
        ]

        available = [
            c for c in image_columns if c in image_rows.columns
        ]

        show_dataframe(image_rows[available])

        colour_data = image_rows[
            ["post_id", "mean_brightness", "mean_saturation"]
        ].melt(
            id_vars="post_id",
            var_name="Metric",
            value_name="Value",
        )

        fig = px.box(
            colour_data,
            x="Metric",
            y="Value",
            title="Image Visual Statistics",
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("No successful image analyses available.")

    st.divider()

    st.subheader("Video Analysis")

    if not video_rows.empty:

        video_columns = [
            "post_id",
            "duration_seconds",
            "sampled_frames",
            "mean_brightness",
            "mean_saturation",
            "scene_change_count",
            "dominant_colour",
        ]

        available = [
            c for c in video_columns if c in video_rows.columns
        ]

        show_dataframe(video_rows[available])

        fig = px.scatter(
            video_rows,
            x="duration_seconds",
            y="scene_change_count",
            size="sampled_frames",
            hover_name="post_id",
            title="Video Duration vs Scene Changes",
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("No successful video analyses available.")

    st.warning(
        "Image analysis measures pixels, colour and visual statistics. "
        "Video analysis samples frames and estimates scene changes. "
        "No audio recognition, object detection or semantic scene "
        "understanding is implemented."
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "BrandLens AI | Multimodal Brand Intelligence | "
    "EcoSip Synthetic Dataset | Experimental Research Prototype"
)
