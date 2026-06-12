"""
src/report_layer.py

PDF reportage layer for the SAAI Hashtag Mood Analyzer.

Creates a polished PDF report from scored posts:
- final topic mood score
- sentiment distribution
- impact summary
- top supporters
- top critics / negative drivers
- controversy drivers
- most impactful posts
- appendix of all posts

Dependencies:
    pip install reportlab matplotlib pandas

Optional:
    This module generates charts using matplotlib.
"""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .impact_multiplier import summarize_topic_impact
from .user_categorizer import aggregate_users, get_user_category_tables


BRAND_BLUE = colors.HexColor("#2563EB")
BRAND_DARK = colors.HexColor("#111827")
BRAND_MUTED = colors.HexColor("#6B7280")
BRAND_LIGHT = colors.HexColor("#EFF6FF")
BRAND_GREEN = colors.HexColor("#16A34A")
BRAND_RED = colors.HexColor("#DC2626")
BRAND_AMBER = colors.HexColor("#D97706")


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(float(value)):,}"
    except Exception:
        return "0"


def _fmt_float(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "0.00"


def _truncate(text: Any, limit: int = 120) -> str:
    text = "" if pd.isna(text) else str(text)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _safe_col(df: pd.DataFrame, col: str, default: Any = "") -> pd.Series:
    if col not in df.columns:
        return pd.Series([default] * len(df))
    return df[col]


def build_styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()

    return {
        "title": ParagraphStyle(
            "SAAITitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            alignment=TA_CENTER,
            textColor=BRAND_DARK,
            spaceAfter=16,
        ),
        "subtitle": ParagraphStyle(
            "SAAISubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=16,
            alignment=TA_CENTER,
            textColor=BRAND_MUTED,
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "SAAIH1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=22,
            textColor=BRAND_DARK,
            spaceBefore=12,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "SAAIH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=18,
            textColor=BRAND_DARK,
            spaceBefore=8,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "SAAIBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            textColor=BRAND_DARK,
            alignment=TA_LEFT,
        ),
        "small": ParagraphStyle(
            "SAAISmall",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=BRAND_MUTED,
        ),
        "metric": ParagraphStyle(
            "SAAIMetric",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=BRAND_DARK,
            alignment=TA_CENTER,
        ),
        "metric_label": ParagraphStyle(
            "SAAIMetricLabel",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=BRAND_MUTED,
            alignment=TA_CENTER,
        ),
    }


def _metric_card(label: str, value: str, styles: Dict[str, ParagraphStyle]) -> List:
    return [
        Paragraph(value, styles["metric"]),
        Paragraph(label, styles["metric_label"]),
    ]


def _make_metric_grid(summary: Dict[str, Any], styles: Dict[str, ParagraphStyle]) -> Table:
    data = [
        [
            _metric_card("Topic Mood Score", _fmt_float(summary["topic_mood_score_100"]), styles),
            _metric_card("Balanced Mood", _fmt_float(summary["balanced_topic_mood_score_100"]), styles),
            _metric_card("Total Posts", _fmt_int(summary["total_posts"]), styles),
            _metric_card("Total Views", _fmt_int(summary["total_views"]), styles),
        ],
        [
            _metric_card("Support Strength", _fmt_float(summary["support_strength_100"]) + "%", styles),
            _metric_card("Negative Pressure", _fmt_float(summary["negative_pressure_100"]) + "%", styles),
            _metric_card("Controversy", _fmt_float(summary["controversy_score_100"]) + "%", styles),
            _metric_card("Attention Score", _fmt_int(summary["attention_score"]), styles),
        ],
    ]

    table = Table(data, colWidths=[1.75 * inch] * 4)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BRAND_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#DBEAFE")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DBEAFE")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def _simple_table(
    headers: List[str],
    rows: List[List[Any]],
    col_widths: List[float],
    font_size: int = 7,
) -> Table:
    data = [headers] + rows
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BRAND_DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#E5E7EB")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9FAFB")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _create_bar_chart(series: pd.Series, title: str, output_path: Path) -> Path:
    counts = series.fillna("unknown").astype(str).value_counts().head(12)

    plt.figure(figsize=(7.5, 3.6))
    counts.plot(kind="bar")
    plt.title(title)
    plt.ylabel("Count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()

    return output_path


def _create_impact_chart(scored_df: pd.DataFrame, output_path: Path) -> Path:
    positive = float(scored_df[scored_df["sentiment_sign"] > 0]["absolute_impact"].sum())
    negative = float(scored_df[scored_df["sentiment_sign"] < 0]["absolute_impact"].sum())
    neutral = float(
        scored_df[scored_df["predicted_sentiment_normalized"] == "neutral"]["absolute_impact"].sum()
    )

    plt.figure(figsize=(6.6, 3.4))
    pd.Series(
        {
            "Positive/Neutral Impact": positive,
            "Negative Impact": negative,
            "Neutral Attention": neutral,
        }
    ).plot(kind="bar")
    plt.title("Impact Distribution")
    plt.ylabel("Absolute Impact")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()

    return output_path


def _chart_image(path: Path, width: float = 6.7 * inch, height: float = 3.2 * inch) -> Image:
    return Image(str(path), width=width, height=height)


def _user_rows(user_df: pd.DataFrame, score_col: str, post_col: str, top_n: int = 8) -> List[List[Any]]:
    if user_df.empty:
        return [["-", "-", "-", "-", "-", "-"]]

    rows = []
    part = user_df.head(top_n)
    for idx, row in part.iterrows():
        rows.append(
            [
                str(idx + 1),
                _safe_text(row.get("author_handle", "")),
                _truncate(row.get("author_name", ""), 28),
                _fmt_int(row.get("total_posts", 0)),
                _fmt_int(row.get("total_views", 0)),
                _fmt_float(row.get(score_col, 0), 1),
                _truncate(row.get(post_col, ""), 90),
            ]
        )
    return rows


def _safe_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _top_post_rows(df: pd.DataFrame, top_n: int = 10, positive: bool = True) -> List[List[Any]]:
    if df.empty:
        return [["-", "-", "-", "-", "-", "-"]]

    if positive:
        part = df.sort_values("signed_impact_score", ascending=False).head(top_n)
    else:
        part = df.sort_values("signed_impact_score", ascending=True).head(top_n)

    rows = []
    for _, row in part.iterrows():
        rows.append(
            [
                _safe_text(row.get("author_handle", "")),
                _safe_text(row.get("predicted_sentiment_normalized", "")),
                _fmt_int(row.get("views", 0)),
                _fmt_int(row.get("likes", 0)),
                _fmt_int(row.get("comments", 0)),
                _fmt_float(row.get("signed_impact_score", 0), 1),
                _truncate(row.get("post_text", ""), 100),
            ]
        )

    return rows


def generate_mood_report(
    scored_df: pd.DataFrame,
    keyword: str,
    output_pdf_path: str | Path,
    report_title: str = "Hashtag Mood and Impact Report",
    top_n: int = 10,
) -> Path:
    """
    Generate a PDF report from a scored post dataframe.

    The dataframe should already contain columns from impact_multiplier.py.
    """
    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    styles = build_styles()
    summary = summarize_topic_impact(scored_df)
    users = aggregate_users(scored_df)
    category_tables = get_user_category_tables(users, top_n=top_n)

    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    story = []

    story.append(Paragraph(report_title, styles["title"]))
    story.append(
        Paragraph(
            f"Subject Keyword: <b>{keyword}</b><br/>Generated on: {datetime.now().strftime('%d %b %Y, %I:%M %p')}",
            styles["subtitle"],
        )
    )
    story.append(Spacer(1, 10))

    story.append(_make_metric_grid(summary, styles))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Executive Summary", styles["h1"]))
    executive_text = (
        f"The topic mood score for <b>{keyword}</b> is "
        f"<b>{_fmt_float(summary['topic_mood_score_100'])}/100</b>, categorized as "
        f"<b>{summary['mood_label']}</b>. The analysis reviewed "
        f"<b>{_fmt_int(summary['total_posts'])}</b> posts with a combined reach of "
        f"<b>{_fmt_int(summary['total_views'])}</b> views. "
        f"The dominant reception category was <b>{summary['dominant_reception_category']}</b>, "
        f"and the dominant engagement category was <b>{summary['dominant_engagement_category']}</b>."
    )
    story.append(Paragraph(executive_text, styles["body"]))

    story.append(Spacer(1, 12))
    story.append(Paragraph("Methodology", styles["h1"]))
    methodology = (
        "The system extracted posts and engagement metrics from X/Twitter search results. "
        "For each post, like, comment, repost, and bookmark ratios were calculated against views. "
        "These ratios were converted into percentile ranks within the dataset so that the model adapts "
        "to each topic. The system then classified every post by reception type and engagement strength. "
        "Finally, sentiment direction and confidence were applied to create a signed impact score."
        "<br/><br/>"
        "<b>Post Impact Score = Views × Reception Multiplier × Engagement Multiplier × Sentiment Direction × Sentiment Confidence</b>"
        "<br/>"
        "<b>Topic Mood Score = Sum of Post Impact Scores ÷ Total Views × 100</b>"
    )
    story.append(Paragraph(methodology, styles["body"]))

    story.append(PageBreak())

    # Charts
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        sentiment_chart = _create_bar_chart(
            scored_df.get("predicted_sentiment_normalized", pd.Series(dtype=str)),
            "Sentiment Distribution",
            tmp / "sentiment_distribution.png",
        )
        reception_chart = _create_bar_chart(
            scored_df.get("reception_category", pd.Series(dtype=str)),
            "Reception Category Distribution",
            tmp / "reception_distribution.png",
        )
        engagement_chart = _create_bar_chart(
            scored_df.get("engagement_category", pd.Series(dtype=str)),
            "Engagement Category Distribution",
            tmp / "engagement_distribution.png",
        )
        impact_chart = _create_impact_chart(scored_df, tmp / "impact_distribution.png")

        story.append(Paragraph("Sentiment and Impact Overview", styles["h1"]))
        story.append(_chart_image(sentiment_chart))
        story.append(Spacer(1, 8))
        story.append(_chart_image(impact_chart))
        story.append(PageBreak())

        story.append(Paragraph("Reception and Engagement Patterns", styles["h1"]))
        story.append(_chart_image(reception_chart))
        story.append(Spacer(1, 8))
        story.append(_chart_image(engagement_chart))
        story.append(PageBreak())

        # Top supporters
        story.append(Paragraph("Top Supporters", styles["h1"]))
        story.append(
            Paragraph(
                "These handles created the highest positive impact for the topic.",
                styles["body"],
            )
        )
        supporter_rows = _user_rows(
            category_tables["top_supporters"],
            score_col="supporter_score",
            post_col="best_positive_post",
            top_n=top_n,
        )
        story.append(
            _simple_table(
                ["Rank", "Handle", "Name", "Posts", "Views", "Support Score", "Representative Post"],
                supporter_rows,
                [0.35 * inch, 0.9 * inch, 1.0 * inch, 0.45 * inch, 0.75 * inch, 0.85 * inch, 2.6 * inch],
            )
        )
        story.append(PageBreak())

        # Top critics / negative drivers
        story.append(Paragraph("Top Critics / Negative Drivers", styles["h1"]))
        story.append(
            Paragraph(
                "These handles created the highest negative pressure or criticism around the topic.",
                styles["body"],
            )
        )
        critic_rows = _user_rows(
            category_tables["top_critics"],
            score_col="critic_score",
            post_col="best_negative_post",
            top_n=top_n,
        )
        story.append(
            _simple_table(
                ["Rank", "Handle", "Name", "Posts", "Views", "Critic Score", "Representative Post"],
                critic_rows,
                [0.35 * inch, 0.9 * inch, 1.0 * inch, 0.45 * inch, 0.75 * inch, 0.85 * inch, 2.6 * inch],
            )
        )
        story.append(PageBreak())

        # Controversy drivers
        story.append(Paragraph("Controversy Drivers", styles["h1"]))
        story.append(
            Paragraph(
                "These handles generated high discussion, repost spread, or outrage-style reactions.",
                styles["body"],
            )
        )
        controversy_rows = _user_rows(
            category_tables["controversy_drivers"],
            score_col="controversy_score",
            post_col="most_impactful_post",
            top_n=top_n,
        )
        story.append(
            _simple_table(
                ["Rank", "Handle", "Name", "Posts", "Views", "Controversy", "Representative Post"],
                controversy_rows,
                [0.35 * inch, 0.9 * inch, 1.0 * inch, 0.45 * inch, 0.75 * inch, 0.85 * inch, 2.6 * inch],
            )
        )
        story.append(PageBreak())

        # Most impactful posts
        story.append(Paragraph("Most Impactful Positive Posts", styles["h1"]))
        story.append(
            _simple_table(
                ["Handle", "Sentiment", "Views", "Likes", "Comments", "Impact", "Post"],
                _top_post_rows(scored_df, top_n=top_n, positive=True),
                [0.9 * inch, 0.65 * inch, 0.7 * inch, 0.65 * inch, 0.7 * inch, 0.75 * inch, 2.8 * inch],
            )
        )
        story.append(PageBreak())

        story.append(Paragraph("Most Impactful Negative Posts", styles["h1"]))
        story.append(
            _simple_table(
                ["Handle", "Sentiment", "Views", "Likes", "Comments", "Impact", "Post"],
                _top_post_rows(scored_df, top_n=top_n, positive=False),
                [0.9 * inch, 0.65 * inch, 0.7 * inch, 0.65 * inch, 0.7 * inch, 0.75 * inch, 2.8 * inch],
            )
        )
        story.append(PageBreak())

        # Appendix
        story.append(Paragraph("Appendix: All Scored Posts", styles["h1"]))
        appendix_rows = []
        appendix = scored_df.sort_values("absolute_impact", ascending=False).head(100)
        for _, row in appendix.iterrows():
            appendix_rows.append(
                [
                    _safe_text(row.get("author_handle", "")),
                    _safe_text(row.get("predicted_sentiment_normalized", "")),
                    _fmt_int(row.get("views", 0)),
                    _safe_text(row.get("reception_category", "")),
                    _safe_text(row.get("engagement_category", "")),
                    _fmt_float(row.get("signed_impact_score", 0), 1),
                    _truncate(row.get("post_text", ""), 90),
                ]
            )

        story.append(
            _simple_table(
                ["Handle", "Sentiment", "Views", "Reception", "Engagement", "Signed Impact", "Post"],
                appendix_rows,
                [0.8 * inch, 0.65 * inch, 0.65 * inch, 0.9 * inch, 0.9 * inch, 0.85 * inch, 2.6 * inch],
                font_size=6,
            )
        )

        doc.build(story)

    return output_pdf_path
