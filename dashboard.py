from __future__ import annotations

from pathlib import Path
import re

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_TITLE = "Customer Feedback Intelligence Dashboard"
DEFAULT_FILES = [
    Path("customer_feedback_enriched.csv"),
    Path("customer_feedback_cleaned.csv"),
    Path("customer_feedback_final_clean.csv"),
    Path("archive/intermediate_data/customer_feedback_final_clean.csv"),
]
MODEL_FILE = Path("feedback_model.joblib")
EXPECTED_SOURCES = ["support_ticket", "app_store_review", "survey_comment", "unknown"]
EXPECTED_SENTIMENTS = ["positive", "negative", "neutral"]
EXPECTED_CATEGORIES = ["Billing", "App Bug", "Delivery", "Staff/Support", "Other"]

POSITIVE_HINTS = {
    "great", "good", "best", "fantastic", "love", "smooth", "quick", "fast",
    "helpful", "friendly", "brilliant", "amazing", "fresh", "solved", "thank you",
}
NEGATIVE_HINTS = {
    "missing", "late", "wrong", "rude", "crash", "crashed", "failed", "refund",
    "charged", "deducted", "cancelled", "cannot", "could not", "greyed out",
    "stuck", "freezes", "cold", "spilled", "complaint", "ridiculous", "disconnected",
}
CATEGORY_HINTS = {
    "Billing": {"refund", "charged", "deducted", "invoice", "payment", "bill", "fee", "subscription", "card", "checkout"},
    "App Bug": {"app", "crash", "crashed", "login", "button", "loading", "stuck", "update", "battery", "notifications", "map screen", "search bar"},
    "Delivery": {"delivery", "driver", "door", "missing from my delivery", "late", "cold", "spilled", "did not arrive"},
    "Staff/Support": {"support", "agent", "customer care", "staff", "rude", "hold for", "emails", "replied", "handled it"},
}


st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1500px; }
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #334155 100%);
        color: white; padding: 1.3rem 1.5rem; border-radius: 18px;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.18); margin-bottom: 1rem;
    }
    .hero h1 { margin: 0; font-size: 2rem; }
    .hero p { margin: 0.35rem 0 0 0; color: rgba(255, 255, 255, 0.82); }
    .section-card {
        background: white; border: 1px solid #e5e7eb; border-radius: 16px;
        padding: 1rem 1.1rem; box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }
    .insight-box {
        background: linear-gradient(180deg, #f8fafc 0%, #eff6ff 100%);
        border: 1px solid #dbeafe; border-left: 6px solid #2563eb; border-radius: 16px;
        padding: 1rem 1.1rem; margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_model_artifact():
    if not MODEL_FILE.exists():
        return None
    return joblib.load(MODEL_FILE)


def detect_default_file() -> Path | None:
    for candidate in DEFAULT_FILES:
        if candidate.exists():
            return candidate
    return None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]

    aliases = {
        "sentiment_label": "sentiment",
        "sentiment_score": "sentiment",
        "category_label": "category",
        "summary_text": "summary",
        "timestamp_standardized": "timestamp",
        "source_original": "source",
        "rating_original": "rating",
        "feedback_text_original": "feedback_text",
    }
    for old, new in aliases.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})

    for required in ["id", "timestamp", "source", "rating", "feedback_text", "sentiment", "category", "summary"]:
        if required not in df.columns:
            df[required] = pd.NA
    return df


def coerce_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    df["source"] = (
        df["source"].astype("string").fillna("unknown").str.strip().str.lower().replace({"": "unknown", "nan": "unknown", "none": "unknown", "null": "unknown"})
    )
    df.loc[~df["source"].isin(EXPECTED_SOURCES), "source"] = "unknown"

    df["sentiment"] = df["sentiment"].astype("string").fillna("neutral").str.strip().str.lower()
    df.loc[~df["sentiment"].isin(EXPECTED_SENTIMENTS), "sentiment"] = "neutral"

    df["category"] = df["category"].astype("string").fillna("Other").str.strip()
    df.loc[~df["category"].isin(EXPECTED_CATEGORIES), "category"] = "Other"

    df["summary"] = df["summary"].astype("string").fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    df["feedback_text"] = df["feedback_text"].astype("string").fillna("").str.replace(r"\s+", " ", regex=True).str.strip()

    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"], keep="first")
    if {"feedback_text", "sentiment", "category", "summary"}.issubset(df.columns):
        df = df.drop_duplicates(subset=["feedback_text", "sentiment", "category", "summary"], keep="first")
    return df


def normalize_text_for_prediction(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).replace("\n", " ").replace("\t", " ").lower().strip()
    return re.sub(r"\s+", " ", text)


def rule_based_sentiment(text: str, rating: object | None = None) -> str:
    lowered = normalize_text_for_prediction(text)
    negative_hits = sum(hint in lowered for hint in NEGATIVE_HINTS)
    positive_hits = sum(hint in lowered for hint in POSITIVE_HINTS)

    sarcastic_negative = any(
        phrase in lowered
        for phrase in [
            "oh great",
            "what a wonderful",
            "just love it",
            "exactly what i wanted",
            "perfect, the app froze",
            "brilliant, my refund",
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
            numeric = float(rating)
            if numeric <= 2:
                return "negative"
            if numeric >= 4:
                return "positive"
        except (TypeError, ValueError):
            pass
    return "neutral"


def rule_based_category(text: str) -> str:
    lowered = normalize_text_for_prediction(text)
    for category, hints in CATEGORY_HINTS.items():
        if any(hint in lowered for hint in hints):
            return category
    return "Other"


def summarize_text(text: str) -> str:
    cleaned = normalize_text_for_prediction(text)
    if not cleaned:
        return "Customer feedback was not descriptive."
    summary = re.split(r"(?<=[.!?])\s+", cleaned)[0].strip().rstrip(".!?")
    if len(summary) > 140:
        summary = summary[:137].rstrip() + "..."
    return summary[:1].upper() + summary[1:] if summary else "Customer feedback was not descriptive."


def predict_feedback(df: pd.DataFrame, artifact: dict | None) -> pd.DataFrame:
    predicted = df.copy()
    if "feedback_text" not in predicted.columns:
        return predicted

    text_series = predicted["feedback_text"].astype(str).map(normalize_text_for_prediction)
    predicted["predicted_summary"] = text_series.map(summarize_text)
    predicted["predicted_sentiment"] = text_series.map(lambda text: rule_based_sentiment(text, None))
    predicted["predicted_category"] = text_series.map(rule_based_category)

    if artifact is not None and not predicted.empty and "sentiment_model" in artifact and "category_model" in artifact:
        sentiment_probs = artifact["sentiment_model"].predict_proba(text_series)
        category_probs = artifact["category_model"].predict_proba(text_series)
        sentiment_labels = artifact["sentiment_model"].classes_
        category_labels = artifact["category_model"].classes_

        model_sentiments = sentiment_labels[sentiment_probs.argmax(axis=1)]
        model_categories = category_labels[category_probs.argmax(axis=1)]
        sentiment_confidence = sentiment_probs.max(axis=1)
        category_confidence = category_probs.max(axis=1)

        predicted["predicted_sentiment"] = [
            model if conf >= 0.55 else fallback
            for model, fallback, conf in zip(model_sentiments, predicted["predicted_sentiment"], sentiment_confidence)
        ]
        predicted["predicted_category"] = [
            model if conf >= 0.45 else fallback
            for model, fallback, conf in zip(model_categories, predicted["predicted_category"], category_confidence)
        ]

    return predicted


def filter_data(
    df: pd.DataFrame,
    sources: list[str],
    sentiments: list[str],
    categories: list[str],
    rating_range: tuple[float, float] | None,
    date_range: tuple[pd.Timestamp, pd.Timestamp] | None,
    search: str,
) -> pd.DataFrame:
    filtered = df.copy()
    if sources:
        filtered = filtered[filtered["source"].isin(sources)]
    if sentiments:
        filtered = filtered[filtered["sentiment"].isin(sentiments)]
    if categories:
        filtered = filtered[filtered["category"].isin(categories)]
    if rating_range is not None:
        low, high = rating_range
        filtered = filtered[filtered["rating"].between(low, high, inclusive="both") | filtered["rating"].isna()]
    if date_range is not None:
        start, end = date_range
        filtered = filtered[filtered["timestamp"].between(start, end, inclusive="both") | filtered["timestamp"].isna()]
    if search.strip():
        query = search.strip().lower()
        mask = False
        for column in ["feedback_text", "summary", "category", "source", "sentiment"]:
            mask = mask | filtered[column].astype(str).str.lower().str.contains(query, na=False)
        filtered = filtered[mask]
    return filtered


def trend_data(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if "timestamp" not in df.columns or df["timestamp"].dropna().empty:
        return {}
    temp = df.dropna(subset=["timestamp"]).copy()
    temp["month"] = temp["timestamp"].dt.to_period("M").dt.to_timestamp()
    return {
        "volume": temp.groupby("month").size().reset_index(name="count"),
        "sentiment": temp.groupby(["month", "sentiment"]).size().reset_index(name="count"),
        "category": temp.groupby(["month", "category"]).size().reset_index(name="count"),
    }


def business_insights(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return ["No data available for the selected filters."]
    insights: list[str] = []
    category_counts = df["category"].value_counts()
    sentiment_counts = df["sentiment"].value_counts(normalize=True)
    top_category = category_counts.idxmax()
    insights.append(f"{top_category} is the most complained category in the current view.")
    insights.append(f"Negative feedback accounts for {sentiment_counts.get('negative', 0) * 100:.1f}% of filtered feedback.")
    if pd.api.types.is_datetime64_any_dtype(df["timestamp"]) and df["timestamp"].notna().any():
        monthly = df.dropna(subset=["timestamp"]).assign(month=df["timestamp"].dt.to_period("M").dt.to_timestamp())
        app_bug = monthly[monthly["category"] == "App Bug"].groupby("month").size()
        if len(app_bug) >= 2 and app_bug.iloc[-1] > app_bug.iloc[0]:
            insights.append("App Bug issues are increasing over time in the current selection.")
    return insights[:3]


def insight_header(df: pd.DataFrame) -> str:
    if df.empty:
        return "No records match the current filters."
    category = df["category"].value_counts().idxmax()
    neg_pct = df["sentiment"].eq("negative").mean() * 100
    return f"{category} leads complaints in this view, and negative feedback represents {neg_pct:.1f}% of the filtered records."


def render_kpis(df: pd.DataFrame) -> None:
    total = len(df)
    negative_pct = df["sentiment"].eq("negative").mean() * 100 if total else 0
    positive_pct = df["sentiment"].eq("positive").mean() * 100 if total else 0
    neutral_pct = df["sentiment"].eq("neutral").mean() * 100 if total else 0
    top_category = df["category"].value_counts().idxmax() if total else "N/A"
    avg_rating = df["rating"].mean(skipna=True) if df["rating"].notna().any() else float("nan")

    cols = st.columns(6)
    cols[0].metric("Total Feedback", f"{total:,}")
    cols[1].metric("Negative Feedback %", f"{negative_pct:.1f}%")
    cols[2].metric("Positive Feedback %", f"{positive_pct:.1f}%")
    cols[3].metric("Neutral Feedback %", f"{neutral_pct:.1f}%")
    cols[4].metric("Top Complaint Category", top_category)
    cols[5].metric("Average Rating", f"{avg_rating:.2f}" if pd.notna(avg_rating) else "N/A")


def render_charts(df: pd.DataFrame) -> None:
    sent_counts = df["sentiment"].value_counts().reindex(EXPECTED_SENTIMENTS, fill_value=0)
    cat_counts = df["category"].value_counts().reindex(EXPECTED_CATEGORIES, fill_value=0).sort_values(ascending=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Sentiment Distribution")
        pie = go.Figure(
            data=[
                go.Pie(
                    labels=sent_counts.index,
                    values=sent_counts.values,
                    hole=0.45,
                    textinfo="label+percent",
                    marker=dict(colors=["#16a34a", "#dc2626", "#6b7280"]),
                )
            ]
        )
        pie.update_layout(margin=dict(l=8, r=8, t=20, b=8), height=360)
        st.plotly_chart(pie, use_container_width=True)

        bar = px.bar(
            x=sent_counts.index,
            y=sent_counts.values,
            labels={"x": "Sentiment", "y": "Count"},
            color=sent_counts.index,
            color_discrete_map={"positive": "#16a34a", "negative": "#dc2626", "neutral": "#6b7280"},
        )
        bar.update_layout(showlegend=False, height=300, margin=dict(l=8, r=8, t=20, b=8))
        st.plotly_chart(bar, use_container_width=True)

    with right:
        st.subheader("Category Analysis")
        top_3 = cat_counts.sort_values(ascending=False).head(3).index.tolist()
        colors = ["#1d4ed8" if category in top_3 else "#94a3b8" for category in cat_counts.index]
        cat_bar = px.bar(
            x=cat_counts.values,
            y=cat_counts.index,
            orientation="h",
            labels={"x": "Count", "y": "Category"},
            color=cat_counts.index,
            color_discrete_sequence=colors,
        )
        cat_bar.update_layout(showlegend=False, height=420, margin=dict(l=8, r=8, t=20, b=8))
        st.plotly_chart(cat_bar, use_container_width=True)

        breakdown = (cat_counts / max(len(df), 1) * 100).round(1)
        st.caption(", ".join([f"{cat}: {pct}%" for cat, pct in breakdown.items() if pct > 0]))

    st.subheader("Rating Distribution")
    if df["rating"].notna().any():
        rating_fig = px.histogram(df, x="rating", nbins=5, color_discrete_sequence=["#0f766e"])
        rating_fig.update_layout(height=320, margin=dict(l=8, r=8, t=20, b=8), xaxis_title="Rating", yaxis_title="Count")
        st.plotly_chart(rating_fig, use_container_width=True)
    else:
        st.info("No numeric rating data available for this selection.")

    st.subheader("Trend Analysis")
    trends = trend_data(df)
    if trends:
        volume_fig = px.line(trends["volume"], x="month", y="count", markers=True, labels={"month": "Month", "count": "Feedback Count"})
        volume_fig.update_layout(height=320, margin=dict(l=8, r=8, t=20, b=8))
        st.plotly_chart(volume_fig, use_container_width=True)

        sentiment_fig = px.line(trends["sentiment"], x="month", y="count", color="sentiment", markers=True,
                                  color_discrete_map={"positive": "#16a34a", "negative": "#dc2626", "neutral": "#6b7280"})
        sentiment_fig.update_layout(height=340, margin=dict(l=8, r=8, t=20, b=8))
        st.plotly_chart(sentiment_fig, use_container_width=True)

        category_fig = px.line(trends["category"], x="month", y="count", color="category", markers=True)
        category_fig.update_layout(height=340, margin=dict(l=8, r=8, t=20, b=8))
        st.plotly_chart(category_fig, use_container_width=True)
    else:
        st.info("No valid timestamp data available for trend analysis.")


def render_examples(df: pd.DataFrame) -> None:
    st.subheader("Representative Examples")
    if df.empty:
        st.write("No examples available.")
        return
    for category in df["category"].value_counts().head(4).index:
        with st.expander(f"{category} examples", expanded=False):
            examples = df[df["category"] == category].head(3)
            for _, row in examples.iterrows():
                st.markdown(f"**Sentiment:** {row['sentiment'].title()}")
                st.markdown(f"**Summary:** {row['summary']}")
                st.markdown(f"**Original Feedback:** {row['feedback_text']}")
                st.markdown("---")


def render_table(df: pd.DataFrame) -> None:
    st.subheader("Feedback Explorer")
    table_df = df[["id", "timestamp", "source", "rating", "sentiment", "category", "summary", "feedback_text"]].copy()
    page_size = st.selectbox("Rows per page", [10, 25, 50, 100], index=1)
    sort_column = st.selectbox("Sort by", table_df.columns.tolist(), index=0)
    sort_order = st.radio("Sort order", ["Ascending", "Descending"], horizontal=True)
    if not table_df.empty:
        table_df = table_df.sort_values(sort_column, ascending=(sort_order == "Ascending"), na_position="last")
    page_count = max((len(table_df) - 1) // page_size + 1, 1)
    page_number = st.number_input("Page", min_value=1, max_value=page_count, value=1, step=1)
    start = (page_number - 1) * page_size
    end = start + page_size
    st.caption(f"Showing rows {start + 1} to {min(end, len(table_df))} of {len(table_df)}")
    st.dataframe(table_df.iloc[start:end], use_container_width=True, hide_index=True)


def render_predictions(df: pd.DataFrame, artifact: dict | None) -> None:
    if artifact is None:
        st.info("Train the model first with `python train_feedback_model.py` to enable upload-time predictions.")
        return

    st.subheader("Prediction Output")
    prediction_df = predict_feedback(df, artifact)
    show_columns = [col for col in ["id", "feedback_text", "predicted_sentiment", "predicted_category", "predicted_summary"] if col in prediction_df.columns]
    st.dataframe(prediction_df[show_columns], use_container_width=True, hide_index=True)

    if "predicted_sentiment" in prediction_df.columns and "predicted_category" in prediction_df.columns:
        download_df = prediction_df.copy()
        download_df["sentiment"] = download_df["predicted_sentiment"]
        download_df["category"] = download_df["predicted_category"]
        download_df["summary"] = download_df.get("predicted_summary", download_df.get("summary", ""))
        st.download_button(
            label="Download predicted CSV",
            data=download_df.to_csv(index=False).encode("utf-8"),
            file_name="customer_feedback_predicted.csv",
            mime="text/csv",
        )


def main() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>Customer Feedback Intelligence Dashboard</h1>
            <p>Business intelligence view for complaints, sentiment, trends, and representative customer voice.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_artifact = load_model_artifact()
    uploaded_file = st.sidebar.file_uploader("Upload customer feedback CSV", type=["csv"])
    default_file = detect_default_file()
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    elif default_file is not None:
        raw_df = load_csv(str(default_file))
    else:
        st.error("No input file found. Upload a CSV or place customer_feedback_enriched.csv in the workspace.")
        st.stop()

    df = coerce_frame(raw_df)
    st.sidebar.header("Filters")

    source_options = sorted([value for value in df["source"].dropna().unique().tolist() if value])
    selected_sources = st.sidebar.multiselect("Source", source_options, default=source_options)

    sentiment_options = [value for value in EXPECTED_SENTIMENTS if value in df["sentiment"].dropna().unique().tolist()]
    selected_sentiments = st.sidebar.multiselect("Sentiment", sentiment_options, default=sentiment_options)

    category_options = sorted(df["category"].dropna().unique().tolist())
    selected_categories = st.sidebar.multiselect("Category", category_options, default=category_options)

    rating_range = None
    if df["rating"].notna().any():
        rating_min = float(df["rating"].min())
        rating_max = float(df["rating"].max())
        if rating_min < rating_max:
            rating_range = st.sidebar.slider("Rating range", min_value=rating_min, max_value=rating_max, value=(rating_min, rating_max), step=1.0)
        else:
            rating_range = (rating_min, rating_max)

    date_range = None
    if df["timestamp"].notna().any():
        min_date = df["timestamp"].min().date()
        max_date = df["timestamp"].max().date()
        date_selection = st.sidebar.date_input("Date range", value=(min_date, max_date))
        if isinstance(date_selection, tuple) and len(date_selection) == 2:
            date_range = (pd.to_datetime(date_selection[0]), pd.to_datetime(date_selection[1]))

    search_text = st.sidebar.text_input("Search feedback", placeholder="Search summary, feedback text, source, or category")

    filtered_df = filter_data(df, selected_sources, selected_sentiments, selected_categories, rating_range, date_range, search_text)

    render_kpis(filtered_df)

    st.markdown("<div class='insight-box'>", unsafe_allow_html=True)
    st.subheader("Business Insight of the Day")
    st.write(insight_header(filtered_df))
    for item in business_insights(filtered_df):
        st.write(f"- {item}")
    st.markdown("</div>", unsafe_allow_html=True)

    render_charts(filtered_df)
    render_examples(filtered_df)
    render_table(filtered_df)
    render_predictions(filtered_df, model_artifact)

    st.caption("Built for leadership review and business intelligence workflows.")


if __name__ == "__main__":
    main()
