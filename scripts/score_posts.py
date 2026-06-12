"""
scripts/score_posts.py

CLI script to add the Post Impact Multiplier layer to a CSV.

Input:
    CSV with post metrics and sentiment predictions.

Output:
    Scored CSV with impact multiplier columns.

Example:
    python scripts/score_posts.py ^
        --input data/processed/rcb_posts_with_sentiment.csv ^
        --output data/processed/rcb_posts_scored.csv ^
        --sentiment-column predicted_sentiment ^
        --confidence-column sentiment_confidence
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.impact_multiplier import add_post_impact_multiplier, summarize_topic_impact


def main() -> None:
    parser = argparse.ArgumentParser(description="Score posts using the SAAI impact multiplier.")
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output scored CSV path")
    parser.add_argument("--sentiment-column", default="predicted_sentiment")
    parser.add_argument("--confidence-column", default="sentiment_confidence")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    scored = add_post_impact_multiplier(
        df,
        sentiment_column=args.sentiment_column,
        confidence_column=args.confidence_column,
    )
    scored.to_csv(output_path, index=False, encoding="utf-8-sig")

    summary = summarize_topic_impact(scored)

    print(f"Saved scored CSV to: {output_path}")
    print("\nTopic impact summary:")
    for key, value in summary.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
