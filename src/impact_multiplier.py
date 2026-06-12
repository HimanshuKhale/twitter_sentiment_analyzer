"""
src/impact_multiplier.py

Post Impact Multiplier layer for the SAAI Hashtag Mood Analyzer.

Purpose
-------
This module takes post-level social metrics and sentiment predictions, then adds:
- engagement ratios
- percentile ranks
- reception category
- engagement category
- absolute impact score
- balanced/log impact score
- signed mood impact score

Expected input columns
----------------------
Required/expected:
- post_text
- views
- likes
- comments
- reposts
- bookmarks
- predicted_sentiment

Optional:
- sentiment_confidence

Output columns added
--------------------
- like_ratio
- comment_ratio
- repost_ratio
- bookmark_ratio
- support_ratio
- discussion_ratio
- spread_ratio
- weighted_engagement
- *_percentile columns
- reception_category
- engagement_category
- reception_multiplier
- engagement_multiplier
- sentiment_sign
- sentiment_confidence_safe
- absolute_impact
- balanced_impact
- signed_impact_score
- signed_balanced_impact_score
"""

from __future__ import annotations

import math
from typing import Dict, Any

import pandas as pd


# Human-readable multiplier philosophy:
# - Reception multiplier = what kind of social reaction the post is receiving.
# - Engagement multiplier = how intensely people are acting on the post.
# - Sentiment sign = whether this impact helps or hurts the topic mood.
RECEPTION_MULTIPLIERS: Dict[str, float] = {
    "great_support": 1.80,
    "good_support": 1.45,
    "mild_support": 1.15,
    "neutral_attention": 1.00,
    "controversial": 1.55,
    "bad_reception": 1.55,
    "outrage": 2.10,
}

ENGAGEMENT_MULTIPLIERS: Dict[str, float] = {
    "low_engagement": 0.75,
    "medium_engagement": 1.00,
    "high_engagement": 1.35,
    "viral_engagement": 1.80,
}

# Neutral is intentionally weak. Neutral posts indicate attention, not approval.
SENTIMENT_SIGNS: Dict[str, float] = {
    "positive": 1.00,
    "neutral": 0.15,
    "negative": -1.00,
}


def _safe_numeric(series: pd.Series) -> pd.Series:
    """Convert a pandas Series to non-negative numeric values."""
    return pd.to_numeric(series, errors="coerce").fillna(0).clip(lower=0)


def _percentile_rank(series: pd.Series) -> pd.Series:
    """Return percentile ranks from 0 to 1. Handles empty/constant columns safely."""
    if series.empty:
        return series
    return series.rank(pct=True, method="average").fillna(0)


def _normalize_sentiment(value: Any) -> str:
    """Normalize common sentiment outputs into positive/neutral/negative."""
    raw = str(value).strip().lower()

    mapping = {
        "pos": "positive",
        "positive": "positive",
        "1": "positive",
        "2": "positive",
        "4": "positive",
        "neu": "neutral",
        "neutral": "neutral",
        "none": "neutral",
        "irrelevant": "neutral",
        "0": "negative",
        "-1": "negative",
        "neg": "negative",
        "negative": "negative",
    }

    return mapping.get(raw, "neutral")


def classify_reception(row: pd.Series) -> str:
    """
    Classify social reception using percentile-ranked ratios.

    Important interpretation:
    - Likes suggest approval, but not necessarily high spread.
    - Comments suggest discussion intensity, not automatically negativity.
    - Reposts suggest spread power, not automatically support.
    - Sentiment direction is considered to separate strong support from outrage.
    """
    like_p = float(row.get("like_ratio_percentile", 0))
    comment_p = float(row.get("comment_ratio_percentile", 0))
    repost_p = float(row.get("repost_ratio_percentile", 0))
    bookmark_p = float(row.get("bookmark_ratio_percentile", 0))
    sentiment = str(row.get("predicted_sentiment_normalized", "neutral"))

    # Outrage: negative content spreading with high discussion/repost intensity.
    if sentiment == "negative" and comment_p >= 0.70 and repost_p >= 0.60:
        return "outrage"

    # Bad reception: lots of discussion but weak approval.
    if sentiment == "negative" and comment_p >= 0.65 and like_p < 0.60:
        return "bad_reception"

    # Controversial: high discussion/spread, but not clearly supported.
    if comment_p >= 0.75 and repost_p >= 0.55 and like_p < 0.65:
        return "controversial"

    # Great support: high approval and meaningful spread/save.
    if sentiment == "positive" and like_p >= 0.70 and repost_p >= 0.60 and comment_p < 0.80:
        return "great_support"

    # Good support: high approval; spread may or may not be very high.
    if sentiment == "positive" and like_p >= 0.65 and comment_p < 0.75:
        return "good_support"

    # Mild support: likes are decent, but spread/discussion is not strong.
    if sentiment == "positive" and like_p >= 0.50 and repost_p < 0.55 and comment_p < 0.60:
        return "mild_support"

    return "neutral_attention"


def classify_engagement(row: pd.Series) -> str:
    """
    Classify how engaging the post is.

    Engagement is not the same as support. It measures action intensity.
    """
    engagement_p = float(row.get("weighted_engagement_percentile", 0))
    views_p = float(row.get("views_percentile", 0))

    if engagement_p >= 0.85 and views_p >= 0.75:
        return "viral_engagement"

    if engagement_p >= 0.70:
        return "high_engagement"

    if engagement_p >= 0.40:
        return "medium_engagement"

    return "low_engagement"


def add_post_impact_multiplier(
    df: pd.DataFrame,
    sentiment_column: str = "predicted_sentiment",
    confidence_column: str = "sentiment_confidence",
) -> pd.DataFrame:
    """
    Add impact scoring columns to a post dataframe.

    Formula:
        signed_impact_score =
            views
            × reception_multiplier
            × engagement_multiplier
            × sentiment_sign
            × sentiment_confidence

    Also creates a balanced/log version to avoid one viral post dominating everything.
    """
    scored = df.copy()

    for col in ["views", "likes", "comments", "reposts", "bookmarks"]:
        if col not in scored.columns:
            scored[col] = 0
        scored[col] = _safe_numeric(scored[col])

    if sentiment_column not in scored.columns:
        scored[sentiment_column] = "neutral"

    scored["predicted_sentiment_normalized"] = scored[sentiment_column].map(_normalize_sentiment)

    if confidence_column not in scored.columns:
        scored[confidence_column] = 1.0

    scored["sentiment_confidence_safe"] = (
        pd.to_numeric(scored[confidence_column], errors="coerce")
        .fillna(1.0)
        .clip(lower=0.0, upper=1.0)
    )

    scored["views_safe"] = scored["views"].apply(lambda value: max(float(value), 1.0))

    scored["like_ratio"] = scored["likes"] / scored["views_safe"]
    scored["comment_ratio"] = scored["comments"] / scored["views_safe"]
    scored["repost_ratio"] = scored["reposts"] / scored["views_safe"]
    scored["bookmark_ratio"] = scored["bookmarks"] / scored["views_safe"]

    scored["support_ratio"] = (
        scored["likes"] + scored["reposts"] + scored["bookmarks"]
    ) / scored["views_safe"]

    scored["discussion_ratio"] = scored["comments"] / scored["views_safe"]
    scored["spread_ratio"] = scored["reposts"] / scored["views_safe"]

    # Comments/reposts/bookmarks require more effort than likes.
    scored["weighted_engagement"] = (
        1.0 * scored["likes"]
        + 3.0 * scored["comments"]
        + 4.0 * scored["reposts"]
        + 2.0 * scored["bookmarks"]
    ) / scored["views_safe"]

    percentile_columns = {
        "like_ratio_percentile": "like_ratio",
        "comment_ratio_percentile": "comment_ratio",
        "repost_ratio_percentile": "repost_ratio",
        "bookmark_ratio_percentile": "bookmark_ratio",
        "support_ratio_percentile": "support_ratio",
        "discussion_ratio_percentile": "discussion_ratio",
        "spread_ratio_percentile": "spread_ratio",
        "weighted_engagement_percentile": "weighted_engagement",
        "views_percentile": "views",
    }

    for output_col, input_col in percentile_columns.items():
        scored[output_col] = _percentile_rank(scored[input_col])

    scored["reception_category"] = scored.apply(classify_reception, axis=1)
    scored["engagement_category"] = scored.apply(classify_engagement, axis=1)

    scored["reception_multiplier"] = (
        scored["reception_category"].map(RECEPTION_MULTIPLIERS).fillna(1.0)
    )
    scored["engagement_multiplier"] = (
        scored["engagement_category"].map(ENGAGEMENT_MULTIPLIERS).fillna(1.0)
    )
    scored["sentiment_sign"] = (
        scored["predicted_sentiment_normalized"].map(SENTIMENT_SIGNS).fillna(0.15)
    )

    scored["absolute_impact"] = (
        scored["views_safe"]
        * scored["reception_multiplier"]
        * scored["engagement_multiplier"]
        * scored["sentiment_confidence_safe"]
    )

    scored["balanced_impact"] = (
        scored["views_safe"].apply(lambda value: math.log10(value + 1))
        * scored["reception_multiplier"]
        * scored["engagement_multiplier"]
        * scored["sentiment_confidence_safe"]
    )

    scored["signed_impact_score"] = scored["absolute_impact"] * scored["sentiment_sign"]
    scored["signed_balanced_impact_score"] = scored["balanced_impact"] * scored["sentiment_sign"]

    return scored


def summarize_topic_impact(df: pd.DataFrame) -> Dict[str, Any]:
    """Create topic-level summary scores from a scored dataframe."""
    if df.empty:
        return {
            "total_posts": 0,
            "total_views": 0,
            "topic_mood_score_100": 0.0,
            "balanced_topic_mood_score_100": 0.0,
            "attention_score": 0.0,
            "controversy_score_100": 0.0,
            "support_strength_100": 0.0,
            "negative_pressure_100": 0.0,
            "mood_label": "No data",
        }

    total_views = max(float(df["views"].sum()), 1.0)
    total_abs_impact = max(float(df["absolute_impact"].sum()), 1.0)

    raw_signed = float(df["signed_impact_score"].sum())
    raw_balanced = float(df["signed_balanced_impact_score"].sum())

    topic_score_100 = max(-100.0, min(100.0, (raw_signed / total_views) * 100.0))
    balanced_denominator = max(float(df["balanced_impact"].sum()), 1.0)
    balanced_score_100 = max(-100.0, min(100.0, (raw_balanced / balanced_denominator) * 100.0))

    positive_impact = float(df[df["sentiment_sign"] > 0]["absolute_impact"].sum())
    negative_impact = float(df[df["sentiment_sign"] < 0]["absolute_impact"].sum())

    support_strength_100 = (positive_impact / total_abs_impact) * 100.0
    negative_pressure_100 = (negative_impact / total_abs_impact) * 100.0

    controversy_posts = df[df["reception_category"].isin(["controversial", "outrage", "bad_reception"])]
    controversy_score_100 = (
        float(controversy_posts["absolute_impact"].sum()) / total_abs_impact
    ) * 100.0

    attention_score = float(
        df["views"].sum()
        + df["likes"].sum()
        + 3 * df["comments"].sum()
        + 4 * df["reposts"].sum()
        + 2 * df["bookmarks"].sum()
    )

    if topic_score_100 >= 60:
        mood_label = "Strong positive public mood"
    elif topic_score_100 >= 20:
        mood_label = "Positive public mood"
    elif topic_score_100 > -20:
        mood_label = "Mixed or neutral public mood"
    elif topic_score_100 > -60:
        mood_label = "Negative public mood"
    else:
        mood_label = "Strong negative / outrage mood"

    return {
        "total_posts": int(len(df)),
        "total_views": int(df["views"].sum()),
        "raw_signed_impact": raw_signed,
        "topic_mood_score_100": topic_score_100,
        "balanced_topic_mood_score_100": balanced_score_100,
        "attention_score": attention_score,
        "controversy_score_100": controversy_score_100,
        "support_strength_100": support_strength_100,
        "negative_pressure_100": negative_pressure_100,
        "positive_impact": positive_impact,
        "negative_impact": negative_impact,
        "mood_label": mood_label,
        "dominant_reception_category": (
            df["reception_category"].mode().iloc[0]
            if "reception_category" in df.columns and not df["reception_category"].mode().empty
            else "unknown"
        ),
        "dominant_engagement_category": (
            df["engagement_category"].mode().iloc[0]
            if "engagement_category" in df.columns and not df["engagement_category"].mode().empty
            else "unknown"
        ),
    }
