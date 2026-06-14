from __future__ import annotations

from pathlib import Path
import json
import logging
import re

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ENRICHED_CSV = Path("customer_feedback_enriched.csv")
MODEL_FILE = Path("feedback_model.joblib")
REPORT_FILE = Path("feedback_model_report.json")

ALLOWED_SENTIMENTS = ["positive", "negative", "neutral"]
ALLOWED_CATEGORIES = ["Billing", "App Bug", "Delivery", "Staff/Support", "Other"]


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).replace("\n", " ").replace("\t", " ").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def load_training_frame() -> pd.DataFrame:
    if not ENRICHED_CSV.exists():
        raise FileNotFoundError(f"{ENRICHED_CSV} not found.")

    df = pd.read_csv(ENRICHED_CSV)
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]

    # The enriched file in this workspace contains a duplicate sentiment column.
    # Pandas loads it as sentiment and sentiment.1; the second one is the label we want.
    if "sentiment.1" in df.columns:
        df["sentiment"] = df["sentiment.1"]
    elif "sentiment_label" in df.columns:
        df["sentiment"] = df["sentiment_label"]

    required = ["feedback_text", "sentiment", "category"]
    for column in required:
        if column not in df.columns:
            raise ValueError(f"Missing required training column: {column}")

    df = df.dropna(subset=["feedback_text", "sentiment", "category"]).copy()
    df["feedback_text"] = df["feedback_text"].map(normalize_text)
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    df["category"] = df["category"].astype(str).str.strip()
    df = df[df["feedback_text"] != ""]
    df = df[df["sentiment"].isin(ALLOWED_SENTIMENTS)]
    df = df[df["category"].isin(ALLOWED_CATEGORIES)]
    df = df.drop_duplicates(subset=["feedback_text", "sentiment", "category"], keep="first")
    return df


def build_model() -> tuple[Pipeline, Pipeline, pd.DataFrame, pd.DataFrame]:
    df = load_training_frame()
    if len(df) < 20:
        raise ValueError("Not enough labeled examples to train a stable model.")

    X = df[["feedback_text"]]
    sentiment_y = df["sentiment"]
    category_y = df["category"]

    X_train, X_test, sent_train, sent_test = train_test_split(
        X, sentiment_y, test_size=0.2, random_state=42, stratify=sentiment_y
    )
    _, _, cat_train, cat_test = train_test_split(
        X, category_y, test_size=0.2, random_state=42, stratify=category_y
    )

    sentiment_model = Pipeline(
        steps=[
            ("vectorizer", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000)),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    category_model = Pipeline(
        steps=[
            ("vectorizer", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000)),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )

    sentiment_model.fit(X_train["feedback_text"], sent_train)
    category_model.fit(X_train["feedback_text"], cat_train)

    sent_pred = sentiment_model.predict(X_test["feedback_text"])
    cat_pred = category_model.predict(X_test["feedback_text"])

    metrics = {
        "rows_used": int(len(df)),
        "sentiment_accuracy": float(accuracy_score(sent_test, sent_pred)),
        "category_accuracy": float(accuracy_score(cat_test, cat_pred)),
        "sentiment_report": classification_report(sent_test, sent_pred, output_dict=True, zero_division=0),
        "category_report": classification_report(cat_test, cat_pred, output_dict=True, zero_division=0),
    }
    return sentiment_model, category_model, df, pd.DataFrame(metrics)


def main() -> None:
    sentiment_model, category_model, df, metrics = build_model()
    artifact = {
        "sentiment_model": sentiment_model,
        "category_model": category_model,
        "allowed_sentiments": ALLOWED_SENTIMENTS,
        "allowed_categories": ALLOWED_CATEGORIES,
        "training_rows": len(df),
    }
    joblib.dump(artifact, MODEL_FILE)
    REPORT_FILE.write_text(metrics.to_json(orient="records", indent=2), encoding="utf-8")
    print(f"Saved model artifact: {MODEL_FILE}")
    print(f"Saved training report: {REPORT_FILE}")


if __name__ == "__main__":
    main()
