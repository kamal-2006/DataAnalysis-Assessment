from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

INPUT_FILE = Path("customer_feedback_enriched.csv")
OUTPUT_FILE = Path("summary_report.md")


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    df = pd.read_csv(path)
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]
    return df


def safe_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def markdown_table(df: pd.DataFrame, index: bool = False) -> str:
    if df.empty:
        return "_No rows available._"
    lines: list[str] = []
    columns = list(df.columns)
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in df.iterrows():
        values = [str(row[col]) for col in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def sentiment_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["sentiment"].fillna("neutral").value_counts().reindex(["positive", "negative", "neutral"], fill_value=0)
    percentages = (counts / max(len(df), 1) * 100).round(1)
    return pd.DataFrame({"count": counts, "percentage": percentages})


def category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["category"].fillna("Other").value_counts()
    percentages = (counts / max(len(df), 1) * 100).round(1)
    out = pd.DataFrame({"count": counts, "percentage": percentages}).sort_values("count", ascending=False)
    return out


def rating_analysis(df: pd.DataFrame) -> str:
    if "rating" not in df.columns or df["rating"].dropna().empty:
        return "Ratings were not available for analysis."

    rating_counts = df["rating"].dropna().round().astype(int).value_counts().sort_index()
    avg_rating = df["rating"].dropna().mean()
    table = pd.DataFrame({"rating": rating_counts.index, "count": rating_counts.values})
    return (
        f"Average rating: **{avg_rating:.2f}**\n\n"
        f"{markdown_table(table, index=False)}"
    )


def monthly_trends(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if "timestamp" not in df.columns:
        return {}
    parsed = safe_datetime(df["timestamp"])
    if parsed.dropna().empty:
        return {}

    temp = df.copy()
    temp["timestamp"] = parsed
    temp = temp.dropna(subset=["timestamp"])
    temp["month"] = temp["timestamp"].dt.to_period("M").dt.to_timestamp()

    result: dict[str, pd.DataFrame] = {}
    result["volume"] = temp.groupby("month").size().reset_index(name="count")
    result["sentiment"] = temp.groupby(["month", "sentiment"]).size().reset_index(name="count")
    result["category"] = temp.groupby(["month", "category"]).size().reset_index(name="count")
    return result


def representative_examples(df: pd.DataFrame, top_n_categories: int = 5, samples_per_category: int = 3) -> str:
    if df.empty:
        return "_No examples available._"

    lines: list[str] = []
    for category in df["category"].fillna("Other").value_counts().head(top_n_categories).index:
        lines.append(f"### {category}")
        subset = df[df["category"].fillna("Other") == category].head(samples_per_category)
        for _, row in subset.iterrows():
            lines.append(f"- **Sentiment:** {row.get('sentiment', 'neutral')}")
            lines.append(f"  - **Summary:** {row.get('summary', '')}")
            lines.append(f"  - **Feedback:** {row.get('feedback_text', '')}")
        lines.append("")
    return "\n".join(lines).strip()


def key_issues(df: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    if df.empty:
        return ["No issues could be derived from an empty dataset."]

    cat = df["category"].fillna("Other").value_counts()
    sent = df["sentiment"].fillna("neutral").value_counts(normalize=True)

    if not cat.empty:
        issues.append(f"{cat.index[0]} is the highest-volume complaint category.")
    if sent.get("negative", 0) >= 0.5:
        issues.append("Negative feedback dominates the current dataset view.")
    elif sent.get("negative", 0) >= 0.3:
        issues.append("Negative feedback is a significant share of the current dataset view.")

    if "rating" in df.columns and df["rating"].notna().any():
        low_rating_share = (df["rating"].dropna() <= 2).mean()
        if low_rating_share > 0.4:
            issues.append("Low ratings are concentrated in a substantial portion of the feedback.")

    return issues[:4]


def business_recommendations(df: pd.DataFrame) -> list[str]:
    recs = [
        "Improve delivery reliability and handoff visibility for customers.",
        "Reduce payment and billing failures, especially duplicate or failed charges.",
        "Stabilize the app around login, checkout, and loading issues.",
        "Speed up support response times and improve resolution quality.",
    ]
    return recs


def build_report(df: pd.DataFrame) -> str:
    total_records = len(df)
    enriched_records = df[["sentiment", "category", "summary"]].dropna(how="all").shape[0] if {"sentiment", "category", "summary"}.issubset(df.columns) else total_records

    sent_df = sentiment_breakdown(df)
    cat_df = category_breakdown(df)
    top_5 = cat_df.head(5)
    report_lines: list[str] = []

    report_lines.append("# Customer Feedback Intelligence Report")
    report_lines.append("")
    report_lines.append("## Executive Summary")
    report_lines.append(
        "This report summarizes sentiment, complaint categories, and representative customer feedback to support business decision-making."
    )
    report_lines.append("")
    report_lines.append("## Data Overview")
    report_lines.append(f"- Total records processed: {total_records}")
    report_lines.append(f"- Total records enriched: {enriched_records}")
    report_lines.append("")
    report_lines.append("## Sentiment Breakdown")
    report_lines.append(markdown_table(sent_df.reset_index().rename(columns={"index": "sentiment"}), index=False))
    report_lines.append("")
    report_lines.append("## Top Complaint Categories")
    report_lines.append(markdown_table(top_5.reset_index().rename(columns={"index": "category"}), index=False))
    report_lines.append("")
    report_lines.append("## Key Customer Issues")
    for issue in key_issues(df):
        report_lines.append(f"- {issue}")
    report_lines.append("")
    report_lines.append("## Trend Analysis")
    trends = monthly_trends(df)
    if trends:
        report_lines.append("### Feedback Volume by Month")
        report_lines.append(markdown_table(trends["volume"], index=False))
        report_lines.append("")
        report_lines.append("### Sentiment Trend by Month")
        report_lines.append(markdown_table(trends["sentiment"].head(12), index=False))
        report_lines.append("")
        report_lines.append("### Category Trend by Month")
        report_lines.append(markdown_table(trends["category"].head(12), index=False))
    else:
        report_lines.append("_Timestamp data was unavailable or invalid, so trend analysis was skipped._")
    report_lines.append("")
    report_lines.append("## Representative Customer Feedback")
    report_lines.append(representative_examples(df))
    report_lines.append("")
    report_lines.append("## Business Recommendations")
    for recommendation in business_recommendations(df):
        report_lines.append(f"- {recommendation}")
    report_lines.append("")

    return "\n".join(report_lines)


def main() -> None:
    df = load_data(INPUT_FILE)
    report = build_report(df)
    OUTPUT_FILE.write_text(report, encoding="utf-8")
    print(f"Report saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
