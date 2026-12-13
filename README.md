# BrandLens AI
### Multimodal Social Media Content and Brand Intelligence Platform

**Understand your brand. Detect inconsistencies. Discover opportunities.**

BrandLens AI is a multimodal social media content and brand intelligence platform designed to analyse social media content, extract brand identity signals, identify content similarities, explore engagement patterns, and generate brand-aligned content proposals.

> **Dataset notice:** EcoSip is a fictional reusable-bottle brand. All 100 social media posts, captions, images, videos, and engagement values used in this prototype are synthetically generated. They are not real customer or campaign data.

---

## 1. Project Overview

Brands publish content across multiple social media platforms. Maintaining a consistent brand identity while discovering new content opportunities can be challenging.

BrandLens AI provides an integrated workspace to:

- Analyse social media captions, hashtags, images, and videos.
- Extract a structured brand identity profile.
- Evaluate brand consistency using explainable heuristic scores.
- Detect exact duplicates, near-duplicates, and repeated creative concepts.
- Explore engagement patterns across platforms and media formats.
- Generate platform-specific content suggestions.
- Develop campaign concepts and short-form video storyboards.

The prototype uses a synthetic dataset to demonstrate the complete workflow without depending on private social media accounts or external platform APIs.

## 2. Dashboard Modules

The application contains eight main modules.

| Module | Description |
|---|---|
| Overview | Displays the overall brand intelligence dashboard and dataset summary. |
| Brand DNA | Extracts brand tone, keywords, audience signals, visual characteristics, and content identity. |
| Brand Consistency | Evaluates posts against the declared brand identity using weighted heuristic scoring. |
| Content Novelty | Identifies duplicate content, similar posts, and repeated creative concepts. |
| Performance Intelligence | Analyses engagement patterns and provides experimental engagement predictions. |
| Content Studio | Generates platform-specific captions, hashtags, calls to action, and content suggestions. |
| Campaign Lab | Generates ten campaign concepts based on the fictional brand identity. |
| Media Intelligence | Analyses image characteristics and sampled video frames. |

## 3. System Architecture

The application follows a modular Python architecture.

```text
             SYNTHETIC SOCIAL MEDIA DATA
                         |
                         v
                  Data Loader
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
     Text Analysis   Image Analysis  Video Analysis
          |              |              |
          +--------------+--------------+
                         |
                         v
                  Brand DNA Engine
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
    Consistency      Novelty       Performance
      Engine         Engine         Analysis
          |              |              |
          +--------------+--------------+
                         |
                         v
                 Content Generation
                         |
                         v
                Campaign Intelligence
                         |
                         v
                Streamlit Dashboard
```

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and analysis logic |
| Streamlit | Interactive dashboard |
| Pandas | Dataset processing and analysis |
| NumPy | Numerical and image-statistical operations |
| Scikit-learn | TF-IDF, similarity analysis, and experimental prediction |
| VADER Sentiment | Rule-based sentiment analysis |
| OpenCV | Image and video frame processing |
| Pillow | Image processing |
| ImageHash | Perceptual image similarity |
| Plotly | Interactive dashboard visualisations |
| Pytest | Automated testing |

## 5. Project Structure

```text
BrandLens-AI/
│
├── app.py
├── requirements.txt
├── README.md
│
├── brandlens/
│   ├── config.py
│   ├── data_loader.py
│   ├── text_analysis.py
│   ├── vision_analysis.py
│   ├── video_analysis.py
│   ├── brand_dna.py
│   ├── consistency.py
│   ├── novelty.py
│   ├── performance.py
│   └── generator.py
│
├── scripts/
│   ├── generate_data.py
│   └── generate_media.py
│
├── data/
│   └── synthetic/
│       ├── ecosip_posts.csv
│       ├── images/
│       └── videos/
│
└── tests/
    └── test_performance.py
```

## 6. Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- pip

### Step 1: Clone the repository

```bash
git clone https://github.com/Beaula005/BrandLens-AI.git
cd BrandLens-AI
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell:**
```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### Step 3: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Generate the synthetic dataset

```bash
python scripts/generate_data.py
```

### Step 5: Generate synthetic media

```bash
python scripts/generate_media.py
```

### Step 6: Launch the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## 7. Core Intelligence Engines

### 7.1 Brand DNA Engine

Builds a structured brand identity profile using:

- Declared brand attributes.
- Caption vocabulary and tone signals.
- Hashtag patterns.
- Keyword-based audience signals.
- Image colour and visual statistics.
- Video frame characteristics.

The output combines declared brand information with observed dataset signals.

### 7.2 Brand Consistency Engine

Uses a weighted heuristic scoring approach to estimate how closely each post aligns with the declared brand identity.

| Component | Weight |
|---|---:|
| Colour | 25% |
| Tone | 20% |
| Message | 20% |
| Hashtag | 20% |
| Audience | 15% |

The engine provides component-level scores and explanations.

These scores are heuristic indicators, not validated real-world brand measurements.

### 7.3 Content Novelty Engine

Examines potential content repetition using:

- SHA-256 file hashing.
- Normalised text matching.
- TF-IDF and cosine similarity.
- Keyword-based concept similarity.
- Perceptual image hashing.
- Sampled video-frame comparisons.

Similarity thresholds are heuristic. A similarity score alone does not establish whether content is semantically original.

### 7.4 Performance Intelligence

Calculates engagement rate using:

```text
Engagement Rate (%) =
((Likes + Comments + Shares + Saves) / Reach) * 100
```

Analyses engagement across:

- Social media platforms.
- Image and video formats.
- Monthly trends.
- Engagement distributions.

A Random Forest regression model is compared with a mean-prediction baseline.

**Important:** Model evaluation uses synthetic engagement data and a random train-test split. Results are experimental and must not be interpreted as evidence of real campaign performance.

### 7.5 Content Generation Engine

Uses rule-based templates and curated content patterns to generate:

- Platform-specific captions.
- Hashtag suggestions.
- Calls to action.
- Tone directions.
- Short-form video storyboard concepts.
- Ten campaign concepts.

No external LLM is used. Video concepts are written storyboards, not rendered video files.

## 8. Image and Video Analysis

### Image Analysis

The image analysis module extracts measurable visual characteristics, including:

- Dominant colour information.
- Brightness.
- Contrast.
- Saturation.
- Colourfulness.
- Edge density.

### Video Analysis

The video analysis module:

- Reads video files using OpenCV.
- Samples frames at configured intervals.
- Calculates frame-level visual statistics.
- Estimates scene changes using pixel differences.

**Current limitations:** The prototype does not implement audio recognition, object detection, action recognition, or semantic scene understanding.

## 9. Dataset Information

The prototype uses a fictional brand called **EcoSip**, which represents a reusable drink bottle brand.

The synthetic dataset contains:

- 100 generated social media posts.
- Instagram, Facebook, and LinkedIn platform labels.
- Generated captions and hashtags.
- Synthetic image and video media.
- Synthetic reach and engagement values.
- Planted duplicate and near-duplicate examples for testing.

The dataset generator also creates a separate synthetic labels file for controlled testing. The analysis pipeline does not use that answer-key file to calculate its results.

All generated media is illustrative and is not real product photography or real campaign material.

## 10. Testing

Run the automated test suite:

```bash
python -m pytest -v
```

The current automated suite contains 11 performance-analysis tests covering:

- Successful performance analysis.
- Engagement summary calculations.
- Platform and media-format analysis.
- Engagement distribution.
- Prediction model execution.
- Prediction metric validity.
- Baseline comparison.
- JSON serialisation.
- Empty dataset handling.
- Missing-column validation.

## 11. Current Limitations and Future Enhancements

This project is an experimental research prototype.

Potential future improvements include:

- Integration with permitted real social media APIs.
- Evaluation using real, labelled brand datasets.
- Advanced image object detection and visual embeddings.
- Semantic text and image understanding.
- Audio and speech analysis for videos.
- Integration with an external LLM for richer content generation.
- More diverse platform-specific creative generation.
- Temporal and time-aware performance prediction.
- Expanded automated testing across all analysis modules.

## 12. Disclaimer

BrandLens AI demonstrates a modular approach to multimodal social media analysis and brand intelligence.

All reported findings are based on a fictional brand and synthetic data. Heuristic scores and experimental model metrics are not validated against real-world campaign outcomes.

The platform is intended for demonstration, experimentation, and further development.

---

**BrandLens AI | Multimodal Social Media Content and Brand Intelligence Platform**

Developed as a technical assignment prototype.
