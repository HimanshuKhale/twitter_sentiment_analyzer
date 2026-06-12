# SAAI Hashtag Mood Reportage Layer

This package adds the final **impact scoring + reportage layer** to the X/Twitter research pipeline.

## Files

```text
src/
├── impact_multiplier.py
├── user_categorizer.py
├── report_layer.py

scripts/
├── score_posts.py
├── generate_mood_report.py
```

## Pipeline

```text
1. Extract posts
2. Predict sentiment
3. Score posts using impact multiplier
4. Aggregate by user handles
5. Generate final PDF report
```

## Required CSV columns

Minimum useful columns:

```text
post_text
views
likes
comments
reposts
bookmarks
author_handle
author_name
predicted_sentiment
sentiment_confidence
```

`sentiment_confidence` is optional. If missing, the system assumes confidence = 1.0.

## Install

```powershell
pip install pandas matplotlib reportlab
```

## Score posts

```powershell
python scripts\score_posts.py ^
  --input data\processed\rcb_posts_with_sentiment.csv ^
  --output data\processed\rcb_posts_scored.csv ^
  --sentiment-column predicted_sentiment ^
  --confidence-column sentiment_confidence
```

## Generate PDF report

```powershell
python scripts\generate_mood_report.py ^
  --input data\processed\rcb_posts_scored.csv ^
  --keyword RCB ^
  --output reports\rcb_mood_report.pdf
```

## One-step report from unscored CSV

```powershell
python scripts\generate_mood_report.py ^
  --input data\processed\rcb_posts_with_sentiment.csv ^
  --keyword RCB ^
  --output reports\rcb_mood_report.pdf ^
  --auto-score
```

## Main formula

```text
Post Impact Score =
Views × Reception Multiplier × Engagement Multiplier × Sentiment Direction × Sentiment Confidence
```

```text
Topic Mood Score =
Sum of Post Impact Scores ÷ Total Views × 100
```

## Report sections

- Executive Summary
- Topic Mood Score
- Methodology
- Sentiment Distribution
- Impact Distribution
- Reception and Engagement Patterns
- Top Supporters
- Top Critics / Negative Drivers
- Controversy Drivers
- Most Impactful Positive Posts
- Most Impactful Negative Posts
- Appendix of all scored posts
```
