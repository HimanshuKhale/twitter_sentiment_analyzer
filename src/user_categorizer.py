"""
src/user_categorizer.py

User/handle categorization layer for the SAAI Hashtag Mood Analyzer.

Purpose
-------
Aggregates scored post-level data by author handle and identifies:
- Top Supporters
- Positive Amplifiers
- Neutral Amplifiers
- Controversy Drivers
- Negative Drivers / Top Critics

This module expects the dataframe to already contain output from:
    src.impact_multiplier.add_post_impact_multiplier()
"""

from __future__ import annotations

from typing import Dict

import pandas as pd


def _safe_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _first_non_empty(series: pd.Series) -> str:
    for value in series:
        text = _safe_text(value)
        if text:
            return text
    return ""


def _truncate(text: str, limit: int = 180) -> str:
    text = _safe_text(text)
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def aggregate_users(scored_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate scored posts by author handle.

    Returns one row per author with:
    - total posts/views/engagement
    - positive/negative/neutral impact
    - controversy score
    - supporter/critic/amplifier scores
    """
    if scored_df.empty:
        return pd.DataFrame()

    df = scored_df.copy()

    if "author_handle" not in df.columns:
        df["author_handle"] = "unknown"

    if "author_name" not in df.columns:
        df["author_name"] = ""

    df["author_handle"] = df["author_handle"].fillna("").astype(str).str.strip()
    df.loc[df["author_handle"] == "", "author_handle"] = "unknown"

    for col in [
        "views",
        "likes",
        "comments",
        "reposts",
        "bookmarks",
        "absolute_impact",
        "signed_impact_score",
        "balanced_impact",
        "signed_balanced_impact_score",
    ]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if "predicted_sentiment_normalized" not in df.columns:
        if "predicted_sentiment" in df.columns:
            df["predicted_sentiment_normalized"] = df["predicted_sentiment"].astype(str).str.lower()
        else:
            df["predicted_sentiment_normalized"] = "neutral"

    # Direction-specific impact buckets.
    df["positive_impact_only"] = df["signed_impact_score"].clip(lower=0)
    df["negative_impact_only"] = df["signed_impact_score"].clip(upper=0).abs()
    df["neutral_impact_only"] = df.apply(
        lambda row: row["absolute_impact"]
        if str(row["predicted_sentiment_normalized"]) == "neutral"
        else 0,
        axis=1,
    )

    df["is_controversial_post"] = df.get("reception_category", "").isin(
        ["controversial", "outrage", "bad_reception"]
    )

    df["controversy_impact_only"] = df.apply(
        lambda row: row["absolute_impact"] if row["is_controversial_post"] else 0,
        axis=1,
    )

    grouped = df.groupby("author_handle", dropna=False)

    user_df = grouped.agg(
        author_name=("author_name", _first_non_empty),
        total_posts=("post_text", "count"),
        total_views=("views", "sum"),
        total_likes=("likes", "sum"),
        total_comments=("comments", "sum"),
        total_reposts=("reposts", "sum"),
        total_bookmarks=("bookmarks", "sum"),
        total_absolute_impact=("absolute_impact", "sum"),
        net_signed_impact=("signed_impact_score", "sum"),
        positive_impact=("positive_impact_only", "sum"),
        negative_impact=("negative_impact_only", "sum"),
        neutral_impact=("neutral_impact_only", "sum"),
        controversy_impact=("controversy_impact_only", "sum"),
        avg_sentiment_confidence=("sentiment_confidence_safe", "mean"),
    ).reset_index()

    # Ratios and category scores.
    user_df["supporter_score"] = user_df["positive_impact"]
    user_df["critic_score"] = user_df["negative_impact"]
    user_df["amplifier_score"] = (
        user_df["total_views"]
        + user_df["total_likes"]
        + 3 * user_df["total_comments"]
        + 4 * user_df["total_reposts"]
        + 2 * user_df["total_bookmarks"]
    )
    user_df["controversy_score"] = user_df["controversy_impact"]

    user_df["support_share"] = user_df["positive_impact"] / user_df["total_absolute_impact"].replace(0, 1)
    user_df["negative_share"] = user_df["negative_impact"] / user_df["total_absolute_impact"].replace(0, 1)
    user_df["controversy_share"] = user_df["controversy_impact"] / user_df["total_absolute_impact"].replace(0, 1)

    user_df["primary_user_category"] = user_df.apply(classify_user, axis=1)

    # Best representative posts for reporting.
    best_posts = []
    for handle, part in df.groupby("author_handle", dropna=False):
        part = part.copy()
        top_positive = part.sort_values("signed_impact_score", ascending=False).head(1)
        top_negative = part.sort_values("signed_impact_score", ascending=True).head(1)
        top_overall = part.sort_values("absolute_impact", ascending=False).head(1)

        best_posts.append(
            {
                "author_handle": handle,
                "best_positive_post": _truncate(top_positive["post_text"].iloc[0]) if not top_positive.empty else "",
                "best_negative_post": _truncate(top_negative["post_text"].iloc[0]) if not top_negative.empty else "",
                "most_impactful_post": _truncate(top_overall["post_text"].iloc[0]) if not top_overall.empty else "",
                "most_impactful_post_url": _safe_text(top_overall["post_url"].iloc[0]) if "post_url" in part.columns and not top_overall.empty else "",
            }
        )

    posts_df = pd.DataFrame(best_posts)
    user_df = user_df.merge(posts_df, on="author_handle", how="left")

    return user_df.sort_values("total_absolute_impact", ascending=False).reset_index(drop=True)


def classify_user(row: pd.Series) -> str:
    """Classify an author into a useful reportage category."""
    support_share = float(row.get("support_share", 0))
    negative_share = float(row.get("negative_share", 0))
    controversy_share = float(row.get("controversy_share", 0))
    total_posts = int(row.get("total_posts", 0))
    total_views = float(row.get("total_views", 0))

    if negative_share >= 0.65 and total_views > 0:
        return "top_critic"

    if controversy_share >= 0.45 and total_views > 0:
        return "controversy_driver"

    if support_share >= 0.70 and total_views > 0:
        return "top_supporter"

    if support_share >= 0.45 and total_posts >= 1:
        return "positive_amplifier"

    if negative_share >= 0.35:
        return "negative_driver"

    return "neutral_amplifier"


def get_user_category_tables(user_df: pd.DataFrame, top_n: int = 10) -> Dict[str, pd.DataFrame]:
    """Return ready-to-render user ranking tables for the report."""
    if user_df.empty:
        empty = pd.DataFrame()
        return {
            "top_supporters": empty,
            "top_critics": empty,
            "positive_amplifiers": empty,
            "neutral_amplifiers": empty,
            "controversy_drivers": empty,
            "negative_drivers": empty,
        }

    return {
        "top_supporters": (
            user_df.sort_values("supporter_score", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        ),
        "top_critics": (
            user_df.sort_values("critic_score", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        ),
        "positive_amplifiers": (
            user_df[user_df["primary_user_category"].isin(["top_supporter", "positive_amplifier"])]
            .sort_values("amplifier_score", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        ),
        "neutral_amplifiers": (
            user_df[user_df["primary_user_category"] == "neutral_amplifier"]
            .sort_values("amplifier_score", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        ),
        "controversy_drivers": (
            user_df.sort_values("controversy_score", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        ),
        "negative_drivers": (
            user_df[user_df["primary_user_category"].isin(["top_critic", "negative_driver"])]
            .sort_values("critic_score", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        ),
    }
