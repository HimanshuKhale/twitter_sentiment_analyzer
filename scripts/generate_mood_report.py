"""
scripts/generate_mood_report.py

CLI script to generate the final PDF reportage layer.

Input:
    Scored CSV produced by scripts/score_posts.py

Output:
    PDF report.

Example:
    python scripts/generate_mood_report.py ^
        --input data/processed/rcb_posts_scored.csv ^
        --keyword RCB ^
        --output reports/rcb_mood_report.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.impact_multiplier import add_post_impact_multiplier
from src.report_layer import generate_mood_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SAAI hashtag mood PDF report.")
    parser.add_argument("--input", required=True, help="Scored CSV path")
    parser.add_argument("--keyword", required=True, help="Subject keyword, e.g. RCB")
    parser.add_argument("--output", required=True, help="Output PDF path")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument(
        "--auto-score",
        action="store_true",
        help="If input is not already scored, add impact multiplier columns before reporting.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    required_scored_cols = {"absolute_impact", "signed_impact_score", "reception_category", "engagement_category"}
    if args.auto_score or not required_scored_cols.issubset(set(df.columns)):
        print("Input does not look fully scored. Applying impact multiplier first...")
        df = add_post_impact_multiplier(df)

    output_path = generate_mood_report(
        scored_df=df,
        keyword=args.keyword,
        output_pdf_path=args.output,
        top_n=args.top_n,
    )

    print(f"Saved mood report to: {output_path}")


if __name__ == "__main__":
    main()
