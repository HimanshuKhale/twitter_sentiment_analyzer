"""
streamlit_app.py

SAAI Twitter/X Mood Report Generator

This app converts the script-based workflow into a Streamlit interface:

1. User enters a topic/keyword.
2. App opens X search and scrolls posts using Playwright.
3. App extracts post text + views/likes/comments/reposts/bookmarks.
4. App predicts sentiment using either:
   - an uploaded/full pipeline model, or
   - a simple built-in fallback sentiment scorer.
5. App applies the Post Impact Multiplier layer.
6. App generates a PDF mood report.
7. User downloads CSVs and PDF.

Expected project layout:

twitter_scrapper/
├── streamlit_app.py
├── scripts/
│   └── x_live_scroll_to_csv.py
├── src/
│   ├── impact_multiplier.py
│   ├── user_categorizer.py
│   └── report_layer.py
├── data/
│   └── processed/
├── reports/
└── artifacts/ optional

Run:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="SAAI X Mood Report Generator",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------

st.markdown(
    """
    <style>
    .main {
        background: #f8fafc;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .saai-hero {
        background: linear-gradient(135deg, #ffffff 0%, #eef6ff 100%);
        border: 1px solid #dbeafe;
        border-radius: 22px;
        padding: 26px 30px;
        margin-bottom: 18px;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.06);
    }
    .saai-hero h1 {
        margin: 0;
        color: #0f172a;
        font-size: 2rem;
        letter-spacing: -0.04em;
    }
    .saai-hero p {
        color: #475569;
        margin-top: 8px;
        font-size: 1rem;
    }
    .metric-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 18px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
    }
    .metric-label {
        color: #64748b;
        font-size: 0.82rem;
        margin-bottom: 4px;
    }
    .metric-value {
        color: #0f172a;
        font-size: 1.55rem;
        font-weight: 800;
    }
    .info-box {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 16px 18px;
        margin: 10px 0;
    }
    .warning-box {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-radius: 16px;
        padding: 14px 16px;
        color: #92400e;
    }
    .success-box {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 16px;
        padding: 14px 16px;
        color: #166534;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def slugify_keyword(keyword: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", keyword.strip().lower()).strip("_")
    return slug or "topic"


def load_module_from_path(module_name: str, path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import module from: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@st.cache_resource(show_spinner=False)
def get_scraper_module():
    return load_module_from_path(
        "x_live_scroll_to_csv",
        PROJECT_ROOT / "scripts" / "x_live_scroll_to_csv.py",
    )


def safe_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Avoid Streamlit Arrow errors by converting mixed object columns to string."""
    safe = df.copy()
    for col in safe.columns:
        if safe[col].dtype == "object":
            safe[col] = safe[col].fillna("").astype(str)
    return safe


def format_int(value: Any) -> str:
    try:
        return f"{int(float(value)):,}"
    except Exception:
        return "0"


def format_float(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "0.00"


# ---------------------------------------------------------------------
# Sentiment layer
# ---------------------------------------------------------------------

POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "love", "loved", "best", "win", "won",
    "happy", "proud", "support", "strong", "beautiful", "brilliant", "awesome",
    "positive", "legend", "champion", "champions", "victory", "respect", "hope",
    "fire", "super", "fantastic", "celebrate", "celebration", "congratulations",
}

NEGATIVE_WORDS = {
    "bad", "worst", "hate", "hated", "angry", "poor", "loss", "lost", "fail",
    "failed", "failure", "negative", "sad", "shame", "shameless", "fraud",
    "scam", "disaster", "terrible", "awful", "boycott", "troll", "cry",
    "cringe", "useless", "pathetic", "broken", "problem", "controversy",
}


def fallback_sentiment(text: str) -> Tuple[str, float]:
    """
    Simple fallback sentiment scorer.

    This is not a replacement for your trained ML model.
    It allows the Streamlit app to run end-to-end even before the model is connected.
    """
    text = str(text).lower()
    tokens = re.findall(r"[a-zA-Z']+", text)

    if not tokens:
        return "neutral", 0.50

    pos_count = sum(1 for token in tokens if token in POSITIVE_WORDS)
    neg_count = sum(1 for token in tokens if token in NEGATIVE_WORDS)

    if pos_count == 0 and neg_count == 0:
        return "neutral", 0.55

    if pos_count > neg_count:
        confidence = min(0.95, 0.55 + (pos_count - neg_count) * 0.10)
        return "positive", confidence

    if neg_count > pos_count:
        confidence = min(0.95, 0.55 + (neg_count - pos_count) * 0.10)
        return "negative", confidence

    return "neutral", 0.60


@st.cache_resource(show_spinner=False)
def load_ml_model(model_path: str):
    """Load an optional sklearn/joblib pipeline."""
    path = Path(model_path)

    if not path.exists():
        return None, f"Model file not found: {path}"

    try:
        import joblib
        model = joblib.load(path)
        if not hasattr(model, "predict"):
            return None, "Loaded object does not have predict()."
        return model, ""
    except Exception as exc:
        return None, str(exc)


def predict_sentiment_dataframe(
    df: pd.DataFrame,
    model_path: str | None = None,
    text_column: str = "post_text",
) -> pd.DataFrame:
    """Add predicted_sentiment and sentiment_confidence columns."""
    out = df.copy()

    if text_column not in out.columns:
        raise ValueError(f"Missing text column: {text_column}")

    texts = out[text_column].fillna("").astype(str).tolist()

    model = None
    model_error = ""

    if model_path:
        model, model_error = load_ml_model(model_path)

    if model is not None:
        preds = model.predict(texts)
        out["predicted_sentiment"] = [str(p).lower() for p in preds]

        # If model supports predict_proba, use max probability as confidence.
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(texts)
                out["sentiment_confidence"] = proba.max(axis=1)
            except Exception:
                out["sentiment_confidence"] = 0.80
        else:
            out["sentiment_confidence"] = 0.80

        out["sentiment_source"] = "ml_model"
        return out

    sentiments = []
    confidences = []

    for text in texts:
        sentiment, confidence = fallback_sentiment(text)
        sentiments.append(sentiment)
        confidences.append(confidence)

    out["predicted_sentiment"] = sentiments
    out["sentiment_confidence"] = confidences
    out["sentiment_source"] = "fallback_lexicon"

    if model_path and model_error:
        out["model_load_warning"] = model_error

    return out


# ---------------------------------------------------------------------
# Impact/report layer imports
# ---------------------------------------------------------------------

def score_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    from src.impact_multiplier import add_post_impact_multiplier, summarize_topic_impact

    scored = add_post_impact_multiplier(df)
    summary = summarize_topic_impact(scored)
    return scored, summary


def generate_pdf_report(scored_df: pd.DataFrame, keyword: str, output_pdf: Path) -> Path:
    from src.report_layer import generate_mood_report

    return generate_mood_report(
        scored_df=scored_df,
        keyword=keyword,
        output_pdf_path=output_pdf,
        top_n=10,
    )


# ---------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------

st.markdown(
    """
    <div class="saai-hero">
        <h1>SAAI X Mood Report Generator</h1>
        <p>
            Search a topic on X/Twitter, collect live posts, calculate sentiment-weighted impact,
            identify top supporters and critics, and generate a PDF report.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Search Setup")

    keyword = st.text_input("Topic / subject keyword", value="RCB")

    search_mode = st.selectbox(
        "Search mode",
        options=["latest", "top", "media", "people"],
        index=0,
        help="Latest usually gives more scrollable posts. Top gives popular search results.",
    )

    max_posts = st.slider("Maximum posts", min_value=10, max_value=500, value=100, step=10)
    max_scrolls = st.slider("Maximum scrolls", min_value=10, max_value=300, value=100, step=10)
    scroll_pause = st.slider("Pause after each scroll", min_value=1.0, max_value=6.0, value=2.0, step=0.5)

    st.divider()

    st.header("Browser/Login")
    headed = st.checkbox(
        "Open visible browser",
        value=True,
        help="Recommended. X often requires login. The browser profile is reused.",
    )

    profile_dir = st.text_input(
        "Playwright profile folder",
        value=".x_playwright_profile",
        help="Keeps your X login session after first login.",
    )

    st.divider()

    st.header("Sentiment Model")
    use_model = st.checkbox("Use trained ML model if available", value=False)

    default_model_path = str(ARTIFACTS_DIR / "best_model" / "full_pipeline.pkl")
    model_path = ""

    if use_model:
        model_path = st.text_input(
            "Model path",
            value=default_model_path,
            help="Should be a sklearn-compatible pipeline with predict().",
        )
        st.caption("If the model fails to load, the app falls back to a simple lexicon scorer.")

    st.divider()

    run_button = st.button("Generate Mood Report", type="primary", use_container_width=True)


# Intro / current files
col_a, col_b, col_c, col_d = st.columns(4)

with col_a:
    st.markdown('<div class="metric-card"><div class="metric-label">Workflow</div><div class="metric-value">4 layers</div></div>', unsafe_allow_html=True)
with col_b:
    st.markdown('<div class="metric-card"><div class="metric-label">Output</div><div class="metric-value">PDF + CSV</div></div>', unsafe_allow_html=True)
with col_c:
    st.markdown('<div class="metric-card"><div class="metric-label">User Analysis</div><div class="metric-value">Handles</div></div>', unsafe_allow_html=True)
with col_d:
    st.markdown('<div class="metric-card"><div class="metric-label">Mood Scale</div><div class="metric-value">-100/+100</div></div>', unsafe_allow_html=True)

st.markdown("")

st.markdown(
    """
    <div class="warning-box">
    <b>Important:</b> X is a dynamic website and may require login. Run the app locally,
    keep the browser window open, and complete login manually if prompted.
    Use this workflow only for compliant classroom/research use and data you are allowed to access.
    </div>
    """,
    unsafe_allow_html=True,
)

if run_button:
    if not keyword.strip():
        st.error("Please enter a keyword.")
        st.stop()

    slug = slugify_keyword(keyword)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    raw_csv_path = DATA_DIR / f"{slug}_{timestamp}_raw_posts.csv"
    sentiment_csv_path = DATA_DIR / f"{slug}_{timestamp}_with_sentiment.csv"
    scored_csv_path = DATA_DIR / f"{slug}_{timestamp}_scored.csv"
    report_pdf_path = REPORTS_DIR / f"{slug}_{timestamp}_mood_report.pdf"

    progress = st.progress(0)
    status = st.empty()

    try:
        status.info("Loading live X scraper...")
        scraper = get_scraper_module()
        progress.progress(5)

        status.info("Opening X search and collecting posts. Complete login if the browser asks.")
        start_time = time.time()

        rows = scraper.collect_posts(
            keyword=keyword.strip(),
            output_path=raw_csv_path,
            max_posts=max_posts,
            mode=search_mode,
            headed=headed,
            user_data_dir=PROJECT_ROOT / profile_dir,
            max_scrolls=max_scrolls,
            scroll_pause=scroll_pause,
        )

        progress.progress(35)

        if not rows:
            st.error("No posts were collected. Check login, search term, or try mode='latest'.")
            st.stop()

        raw_df = pd.DataFrame(rows)
        raw_df.to_csv(raw_csv_path, index=False, encoding="utf-8-sig")

        status.info("Predicting sentiment...")
        sentiment_df = predict_sentiment_dataframe(
            raw_df,
            model_path=model_path if use_model else None,
            text_column="post_text",
        )
        sentiment_df.to_csv(sentiment_csv_path, index=False, encoding="utf-8-sig")
        progress.progress(55)

        status.info("Calculating impact multipliers and topic mood score...")
        scored_df, summary = score_dataframe(sentiment_df)
        scored_df.to_csv(scored_csv_path, index=False, encoding="utf-8-sig")
        progress.progress(75)

        status.info("Generating PDF report...")
        generate_pdf_report(scored_df, keyword.strip(), report_pdf_path)
        progress.progress(100)

        elapsed = time.time() - start_time
        status.success(f"Report generated in {elapsed:.1f} seconds.")

        st.markdown(
            """
            <div class="success-box">
            <b>Done.</b> The app collected posts, predicted sentiment, scored impact,
            categorized handles, and generated the PDF report.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Results summary
        st.subheader("Final Mood Summary")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mood Score", format_float(summary["topic_mood_score_100"]))
        m2.metric("Mood Label", summary["mood_label"])
        m3.metric("Posts", format_int(summary["total_posts"]))
        m4.metric("Views", format_int(summary["total_views"]))

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Support Strength", format_float(summary["support_strength_100"]) + "%")
        m6.metric("Negative Pressure", format_float(summary["negative_pressure_100"]) + "%")
        m7.metric("Controversy", format_float(summary["controversy_score_100"]) + "%")
        m8.metric("Attention Score", format_int(summary["attention_score"]))

        st.subheader("Collected and Scored Posts")
        st.dataframe(
            safe_dataframe(
                scored_df[
                    [
                        "author_handle",
                        "post_text",
                        "views",
                        "likes",
                        "comments",
                        "reposts",
                        "bookmarks",
                        "predicted_sentiment",
                        "sentiment_confidence",
                        "reception_category",
                        "engagement_category",
                        "signed_impact_score",
                    ]
                ]
            ),
            width="stretch",
            height=420,
        )

        st.subheader("Downloads")

        dl1, dl2, dl3 = st.columns(3)

        with dl1:
            st.download_button(
                "Download raw posts CSV",
                data=raw_csv_path.read_bytes(),
                file_name=raw_csv_path.name,
                mime="text/csv",
                use_container_width=True,
            )

        with dl2:
            st.download_button(
                "Download scored CSV",
                data=scored_csv_path.read_bytes(),
                file_name=scored_csv_path.name,
                mime="text/csv",
                use_container_width=True,
            )

        with dl3:
            st.download_button(
                "Download PDF report",
                data=report_pdf_path.read_bytes(),
                file_name=report_pdf_path.name,
                mime="application/pdf",
                use_container_width=True,
            )

        with st.expander("Output file paths"):
            st.code(
                json.dumps(
                    {
                        "raw_csv": str(raw_csv_path),
                        "sentiment_csv": str(sentiment_csv_path),
                        "scored_csv": str(scored_csv_path),
                        "pdf_report": str(report_pdf_path),
                    },
                    indent=2,
                )
            )

    except Exception as exc:
        progress.empty()
        status.error("The report generation failed.")
        st.exception(exc)


st.divider()

with st.expander("How this app calculates the score"):
    st.markdown(
        """
        The app creates two ideas separately:

        **Mood**: whether the topic is positive, neutral, or negative.  
        **Impact**: how much a post matters based on reach and engagement.

        Formula:

        ```text
        Post Impact Score =
        Views × Reception Multiplier × Engagement Multiplier × Sentiment Direction × Sentiment Confidence
        ```

        Final topic score:

        ```text
        Topic Mood Score =
        Sum of Post Impact Scores ÷ Total Views × 100
        ```

        User handles are also aggregated into:

        - Top Supporters
        - Positive Amplifiers
        - Neutral Amplifiers
        - Controversy Drivers
        - Top Critics / Negative Drivers
        """
    )
