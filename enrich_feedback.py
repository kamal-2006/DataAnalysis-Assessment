from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

INPUT_CANDIDATES = [
    Path("customer_feedback_cleaned.csv"),
    Path("customer_feedback_final_clean.csv"),
    Path("step7_rating_validated_data.csv"),
]
OUTPUT_FILE = Path("customer_feedback_enriched.csv")
ALLOWED_SENTIMENTS = {"positive", "negative", "neutral"}
ALLOWED_CATEGORIES = {"Billing", "App Bug", "Delivery", "Staff/Support", "Other"}

POSITIVE_CUES = {
    "great",
    "good",
    "best",
    "fantastic",
    "love",
    "smooth",
    "quick",
    "fast",
    "helpful",
    "friendly",
    "brilliant",
    "amazing",
    "fresh",
    "solved",
    "thank you",
}
NEGATIVE_CUES = {
    "missing",
    "late",
    "wrong",
    "rude",
    "crash",
    "crashed",
    "failed",
    "refund",
    "charged",
    "deducted",
    "cancelled",
    "cancelled",
    "cannot",
    "could not",
    "greyed out",
    "stuck",
    "freezes",
    "freezed",
    "cold",
    "spilled",
    "complaint",
    "ridiculous",
    "disconnected",
}

CATEGORY_RULES = {
    "Billing": {
        "refund",
        "charged",
        "charged twice",
        "deducted",
        "invoice",
        "payment",
        "payment failed",
        "bill",
        "fee",
        "subscription",
        "card",
        "checkout",
    },
    "App Bug": {
        "app",
        "crash",
        "crashed",
        "login",
        "button",
        "loading",
        "stuck",
        "update",
        "battery",
        "notifications",
        "map screen",
        "search bar",
    },
    "Delivery": {
        "delivery",
        "order arrived",
        "driver",
        "door",
        "missing from my delivery",
        "late",
        "cold",
        "spilled",
        "cancelled by the app",
        "did not arrive",
    },
    "Staff/Support": {
        "support",
        "agent",
        "customer care",
        "staff",
        "rude",
        "hold for",
        "emails",
        "replied",
        "handled it",
    },
}

TEMPLATE_NOISE_PATTERNS = [
    r"\(order\s?#\d+\)",
    r"\(order id\s?\d+\)",
    r"\(ticket\s?#\d+\)",
    r"order\s?#\d+",
    r"order\s+id\s+\d+",
    r"ticket\s?#\d+",
    r"agent\s+\w+\s+(handled\s+it|was\s+handling\s+it|was\s+handling|handling\s+it)",
    r"support\s+agent\s+assigned:\s*\w+",
    r"-\s*my\s+\w+\s+order\s+in\s+\w+",
    r"my\s+\w+\s+order\s+in\s+\w+",
    r"my\s+order\s+in\s+\w+",
]


def load_input() -> tuple[pd.DataFrame, Path]:
    for candidate in INPUT_CANDIDATES:
        if candidate.exists():
            logger.info("Loading feedback from %s", candidate)
            return pd.read_csv(candidate), candidate
    raise FileNotFoundError("No input dataset found. Expected a cleaned CSV in the workspace.")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]

    column_aliases = {
        "sentiment_label": "sentiment",
        "category_label": "category",
        "summary_text": "summary",
        "feedback_text_original": "feedback_text",
        "timestamp_standardized": "timestamp",
        "source_original": "source",
        "rating_original": "rating",
    }
    for source_col, target_col in column_aliases.items():
        if source_col in df.columns and target_col not in df.columns:
            df = df.rename(columns={source_col: target_col})

    for required in ["id", "timestamp", "source", "rating", "feedback_text"]:
        if required not in df.columns:
            df[required] = pd.NA
    return df


def clean_template_noise(text: str) -> str:
    cleaned = text
    for pattern in TEMPLATE_NOISE_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    return cleaned.strip(" -,:;.")


def normalize_text(text: object) -> str:
    if pd.isna(text):
        return ""
    return " ".join(str(text).replace("\n", " ").replace("\t", " ").split()).strip()


def summarize_feedback(text: str) -> str:
    cleaned = clean_template_noise(normalize_text(text))
    if not cleaned:
        return "Customer feedback was not descriptive."
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    summary = sentences[0].strip()
    summary = summary.rstrip(".!?")
    if len(summary) > 140:
        summary = summary[:137].rstrip() + "..."
    if summary:
        return summary[0].upper() + summary[1:]
    return "Customer feedback was not descriptive."


def detect_sentiment(text: str, rating: object | None = None) -> str:
    lowered = normalize_text(text).lower()
    negative_hits = sum(cue in lowered for cue in NEGATIVE_CUES)
    positive_hits = sum(cue in lowered for cue in POSITIVE_CUES)

    sarcastic_negative = any(
        phrase in lowered
        for phrase in [
            "oh great",
            "what a wonderful",
            "just love it",
            "exactly what i wanted",
            "brilliant, my refund",
            "perfect, the app froze",
        ]
    )

    if sarcastic_negative:
        return "negative"
    if negative_hits > positive_hits:
        return "negative"
    if positive_hits > negative_hits:
        return "positive"

    if pd.notna(rating):
        try:
            numeric_rating = float(rating)
            if numeric_rating <= 2:
                return "negative"
            if numeric_rating >= 4:
                return "positive"
        except (TypeError, ValueError):
            pass
    return "neutral"


def detect_category(text: str) -> str:
    lowered = normalize_text(text).lower()
    for category, cues in CATEGORY_RULES.items():
        if any(cue in lowered for cue in cues):
            return category
    return "Other"


def validate_label(value: str, allowed: set[str], default: str) -> str:
    return value if value in allowed else default


def enrich_row(row: pd.Series) -> dict[str, object]:
    text = normalize_text(row.get("feedback_text", ""))
    sentiment = detect_sentiment(text, row.get("rating"))
    category = detect_category(text)
    summary = summarize_feedback(text)
    return {
        "sentiment": validate_label(sentiment, ALLOWED_SENTIMENTS, "neutral"),
        "category": validate_label(category, ALLOWED_CATEGORIES, "Other"),
        "summary": summary,
    }


def enrich_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = standardize_columns(df)
    df["feedback_text"] = df["feedback_text"].map(normalize_text)
    df["source"] = df["source"].astype("string").fillna("unknown").str.strip().str.lower()
    df["source"] = df["source"].replace({"": "unknown", "nan": "unknown", "null": "unknown", "none": "unknown"})
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["timestamp"] = df["timestamp"].astype("string").replace({"nan": pd.NA, "None": pd.NA})

    enriched_rows = []
    for _, row in df.iterrows():
        enriched = enrich_row(row)
        enriched_rows.append(enriched)

    enriched_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(enriched_rows)], axis=1)
    output_columns = ["id", "timestamp", "source", "rating", "feedback_text", "sentiment", "category", "summary"]
    enriched_df = enriched_df[output_columns]
    return enriched_df


def main() -> None:
    df, source_path = load_input()
    enriched_df = enrich_dataset(df)
    enriched_df.to_csv(OUTPUT_FILE, index=False)
    logger.info("Enriched %s rows from %s into %s", len(enriched_df), source_path, OUTPUT_FILE)
    print(f"Enriched rows: {len(enriched_df)}")
    print(f"Output saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
