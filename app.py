from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


APP_TITLE = "Customer Feedback Intelligence Dashboard"
DEFAULT_FILES = [
    Path("customer_feedback_enriched.csv"),
    Path("customer_feedback_cleaned.csv"),
    Path("customer_feedback_final_clean.csv"),
]
EXPECTED_SOURCES = ["support_ticket", "app_store_review", "survey_comment", "unknown"]
EXPECTED_SENTIMENTS = ["positive", "negative", "neutral"]
EXPECTED_CATEGORIES = ["Billing", "App Bug", "Delivery", "Staff/Support", "Other"]


st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #111827 45%, #1f2937 100%);
        color: white;
        padding: 1.4rem 1.6rem;
        border-radius: 18px;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.25);
        margin-bottom: 1rem;
    }
    .hero h1 {
        margin: 0;
        font-size: 2rem;
    }
    .hero p {
        margin: 0.35rem 0 0 0;
        color: rgba(255, 255, 255, 0.8);
    }
    .section-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }
    .insight-box {
        background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
        border: 1px solid #dbeafe;
        border-left: 6px solid #2563eb;
        border-radius: 16px;
        padding: 1rem 1.1rem;
        margin-bottom: 1rem;
    }
    .small-note {
        color: #6b7280;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data_from_path(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def detect_default_file() -> Path | None:
    for file_path in DEFAULT_FILES:
        if file_path.exists():
            return file_path
    return None


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    column_lookup = {str(col).strip().lower().replace(" ", "_"): col for col in df.columns}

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

    for target, source_col in aliases.items():
        if target not in column_lookup and source_col in df.columns:
            rename_map[source_col] = target

    df = df.rename(columns=rename_map)
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]

    for required in ["id", "timestamp", "source", "rating", "feedback_text", "sentiment", "category", "summary"]:
        if required not in df.columns:
            df[required] = pd.NA

    return df


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = " ".join(text.split())
    return text


def normalize_category(value: object) -> str:
    text = normalize_text(value)
    mapping = {
        "billing": "Billing",
        "app bug": "App Bug",
        "delivery": "Delivery",
        "staff/support": "Staff/Support",
        "staff support": "Staff/Support",
        "staff": "Staff/Support",
        "support": "Staff/Support",
        "other": "Other",
    }
    return mapping.get(text.lower(), "Other") if text else "Other"


def normalize_sentiment(value: object) -> str:
    text = normalize_text(value).lower()
    if text in {"positive", "negative", "neutral"}:
        return text
    return "neutral"


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = standardize_columns(df.copy())

    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    df["source"] = (
        df["source"]
        .astype("string")
        .fillna("unknown")
        .str.strip()
        .str.lower()
        .replace({"": "unknown", "nan": "unknown", "none": "unknown", "null": "unknown"})
    )
    df.loc[~df["source"].isin(EXPECTED_SOURCES), "source"] = "unknown"

    df["sentiment"] = df["sentiment"].apply(normalize_sentiment)
    df["category"] = df["category"].apply(normalize_category)
    df["summary"] = df["summary"].astype("string").fillna("").map(normalize_text)
    df["feedback_text"] = df["feedback_text"].astype("string").fillna("").map(normalize_text)

    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"], keep="first")

    if {"sentiment", "category", "summary", "feedback_text"}.issubset(df.columns):
        df = df.drop_duplicates(subset=["feedback_text", "sentiment", "category", "summary"], keep="first")

    return df


def filtered_frame(df: pd.DataFrame, source_filter: list[str], sentiment_filter: list[str], category_filter: list[str],
                   rating_range: tuple[float, float] | None, date_range: tuple[pd.Timestamp, pd.Timestamp] | None,
                   search_text: str) -> pd.DataFrame:
    filtered = df.copy()

    if source_filter:
        filtered = filtered[filtered["source"].isin(source_filter)]
    if sentiment_filter:
        filtered = filtered[filtered["sentiment"].isin(sentiment_filter)]
    if category_filter:
        filtered = filtered[filtered["category"].isin(category_filter)]
    if rating_range is not None:
        low, high = rating_range
        filtered = filtered[filtered["rating"].between(low, high, inclusive="both") | filtered["rating"].isna()]
    if date_range is not None and pd.api.types.is_datetime64_any_dtype(filtered["timestamp"]):
        start, end = date_range
        filtered = filtered[filtered["timestamp"].between(start, end, inclusive="both") | filtered["timestamp"].isna()]
    if search_text.strip():
        query = search_text.strip().lower()
        text_cols = ["feedback_text", "summary", "category", "source", "sentiment"]
        mask = False
        for col in text_cols:
            if col in filtered.columns:
                mask = mask | filtered[col].astype(str).str.lower().str.contains(query, na=False)
        filtered = filtered[mask]

    return filtered


def kpi_value(series: pd.Series, label: str) -> float:
    if len(series) == 0:
        return 0.0
    return float(series.astype(bool).mean() * 100) if label.endswith("%") else float(series.mean())


def top_insights(df: pd.DataFrame) -> list[str]:
    insights: list[str] = []
    total = len(df)
    if total == 0:
        return ["No records match the current filters."]

    sentiment_counts = df["sentiment"].value_counts(normalize=True)
    category_counts = df["category"].value_counts()
    top_category = category_counts.index[0]
    top_category_share = category_counts.iloc[0] / total * 100
    negative_share = sentiment_counts.get("negative", 0) * 100
    positive_share = sentiment_counts.get("positive", 0) * 100

    insights.append(f"{top_category} is the most complained category, accounting for {top_category_share:.1f}% of visible feedback.")
    insights.append(f"Negative feedback makes up {negative_share:.1f}% of the current view, while positive feedback is {positive_share:.1f}%.")

    if pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        by_month = df.dropna(subset=["timestamp"]).assign(month=df["timestamp"].dt.to_period("M").dt.to_timestamp())
        if not by_month.empty and "App Bug" in by_month["category"].values:
            monthly = by_month[by_month["category"] == "App Bug"].groupby("month").size()
            if len(monthly) >= 2 and monthly.iloc[-1] > monthly.iloc[0]:
                insights.append("App Bug issues appear to be increasing over time in the current selection.")

    return insights[:3]


st.markdown(
    """
    <div class="hero">
        <h1>Customer Feedback Intelligence Dashboard</h1>
        <p>Leadership view for sentiment, categories, trends, and representative customer voice.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.sidebar.file_uploader("Upload customer feedback CSV", type=["csv"])
default_file = detect_default_file()

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
elif default_file is not None:
    raw_df = load_data_from_path(str(default_file))
else:
    st.error("No dataset found. Upload a CSV or place `customer_feedback_enriched.csv` in the workspace.")
    st.stop()

clean_df = prepare_data(raw_df)

st.sidebar.header("Filters")
source_options = sorted([v for v in clean_df["source"].dropna().unique().tolist() if v])
selected_sources = st.sidebar.multiselect("Source", source_options, default=source_options)

sentiment_options = [s for s in EXPECTED_SENTIMENTS if s in clean_df["sentiment"].dropna().unique().tolist()]
selected_sentiments = st.sidebar.multiselect("Sentiment", sentiment_options, default=sentiment_options)

category_options = sorted(clean_df["category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect("Category", category_options, default=category_options)

rating_range = None
if clean_df["rating"].notna().any():
    rating_min = float(clean_df["rating"].min())
    rating_max = float(clean_df["rating"].max())
    rating_range = st.sidebar.slider("Rating range", min_value=1.0, max_value=5.0, value=(rating_min, rating_max), step=1.0)

if pd.api.types.is_datetime64_any_dtype(clean_df["timestamp"]) and clean_df["timestamp"].notna().any():
    date_min = clean_df["timestamp"].min().to_pydatetime()
    date_max = clean_df["timestamp"].max().to_pydatetime()
    date_range = st.sidebar.date_input("Date range", value=(date_min, date_max))
    if isinstance(date_range, tuple) and len(date_range) == 2:
        date_range = (pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1]))
    else:
        date_range = None
else:
    date_range = None

search_text = st.sidebar.text_input("Search feedback", placeholder="Search summary, feedback text, source, or category")

filtered_df = filtered_frame(clean_df, selected_sources, selected_sentiments, selected_categories, rating_range, date_range, search_text)

col1, col2, col3, col4, col5, col6 = st.columns(6)

total_feedback = len(filtered_df)
negative_pct = (filtered_df["sentiment"].eq("negative").mean() * 100) if total_feedback else 0
positive_pct = (filtered_df["sentiment"].eq("positive").mean() * 100) if total_feedback else 0
neutral_pct = (filtered_df["sentiment"].eq("neutral").mean() * 100) if total_feedback else 0
avg_rating = filtered_df["rating"].mean(skipna=True) if filtered_df["rating"].notna().any() else float("nan")
top_category = filtered_df["category"].value_counts().idxmax() if total_feedback else "N/A"

with col1:
    st.metric("Total Feedback", f"{total_feedback:,}")
with col2:
    st.metric("Negative %", f"{negative_pct:.1f}%", delta=None)
with col3:
    st.metric("Positive %", f"{positive_pct:.1f}%", delta=None)
with col4:
    st.metric("Neutral %", f"{neutral_pct:.1f}%", delta=None)
with col5:
    st.metric("Top Complaint Category", top_category)
with col6:
    st.metric("Average Rating", f"{avg_rating:.2f}" if pd.notna(avg_rating) else "N/A")

st.markdown("<div class='section-card'>", unsafe_allow_html=True)
st.subheader("Top Insight of the Day")
for insight in top_insights(filtered_df):
    st.write(f"- {insight}")
st.markdown("</div>", unsafe_allow_html=True)

sentiment_col, category_col = st.columns(2)

with sentiment_col:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Sentiment Distribution")
    sentiment_counts = filtered_df["sentiment"].value_counts().reindex(EXPECTED_SENTIMENTS, fill_value=0)
    pie_fig = go.Figure(
        data=[
            go.Pie(
                labels=sentiment_counts.index,
                values=sentiment_counts.values,
                hole=0.45,
                textinfo="label+percent",
                marker=dict(colors=["#16a34a", "#dc2626", "#6b7280"]),
            )
        ]
    )
    pie_fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=360, legend_title_text="Sentiment")
    st.plotly_chart(pie_fig, use_container_width=True)

    bar_fig = px.bar(
        x=sentiment_counts.index,
        y=sentiment_counts.values,
        labels={"x": "Sentiment", "y": "Count"},
        color=sentiment_counts.index,
        color_discrete_map={"positive": "#16a34a", "negative": "#dc2626", "neutral": "#6b7280"},
        text=sentiment_counts.values,
    )
    bar_fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=20, b=10), height=320)
    st.plotly_chart(bar_fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with category_col:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Category Analysis")
    category_counts = filtered_df["category"].value_counts().reindex(EXPECTED_CATEGORIES, fill_value=0).sort_values(ascending=True)
    top_3 = category_counts.sort_values(ascending=False).head(3).index.tolist()
    colors = ["#1d4ed8" if cat in top_3 else "#94a3b8" for cat in category_counts.index]
    cat_fig = px.bar(
        x=category_counts.values,
        y=category_counts.index,
        orientation="h",
        labels={"x": "Count", "y": "Category"},
        color=category_counts.index,
        color_discrete_sequence=colors,
        text=category_counts.values,
    )
    cat_fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=20, b=10), height=420)
    st.plotly_chart(cat_fig, use_container_width=True)

    breakdown = (category_counts / max(total_feedback, 1) * 100).round(1)
    st.caption("Percentage breakdown")
    st.write(", ".join([f"{cat}: {pct}%" for cat, pct in breakdown.sort_values(ascending=False).items() if pct > 0]))
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='section-card'>", unsafe_allow_html=True)
st.subheader("Trend Analysis")
if pd.api.types.is_datetime64_any_dtype(filtered_df["timestamp"]) and filtered_df["timestamp"].notna().any():
    trend_df = filtered_df.dropna(subset=["timestamp"]).copy()
    trend_df["day"] = trend_df["timestamp"].dt.date
    trend_df["month"] = trend_df["timestamp"].dt.to_period("M").dt.to_timestamp()

    sent_trend = trend_df.groupby(["month", "sentiment"]).size().reset_index(name="count")
    sent_fig = px.line(sent_trend, x="month", y="count", color="sentiment", markers=True,
                       color_discrete_map={"positive": "#16a34a", "negative": "#dc2626", "neutral": "#6b7280"},
                       labels={"month": "Month", "count": "Feedback Count", "sentiment": "Sentiment"})
    sent_fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(sent_fig, use_container_width=True)

    cat_trend = trend_df.groupby(["month", "category"]).size().reset_index(name="count")
    cat_fig2 = px.line(cat_trend, x="month", y="count", color="category", markers=True,
                       labels={"month": "Month", "count": "Feedback Count", "category": "Category"})
    cat_fig2.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(cat_fig2, use_container_width=True)
else:
    st.info("No valid timestamp data available for trend analysis in the current selection.")
st.markdown("</div>", unsafe_allow_html=True)

if filtered_df["rating"].notna().any():
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Rating Distribution")
    rating_fig = px.histogram(filtered_df, x="rating", nbins=5, color_discrete_sequence=["#0f766e"])
    rating_fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), xaxis_title="Rating", yaxis_title="Count")
    st.plotly_chart(rating_fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='section-card'>", unsafe_allow_html=True)
st.subheader("Representative Examples")
if total_feedback:
    top_categories = filtered_df["category"].value_counts().head(4).index.tolist()
    for category in top_categories:
        with st.expander(f"{category} examples", expanded=(category == top_categories[0])):
            examples = filtered_df[filtered_df["category"] == category].head(3)
            if examples.empty:
                st.write("No examples available.")
            else:
                for _, row in examples.iterrows():
                    st.markdown(f"**Sentiment:** {row['sentiment'].title()}")
                    st.markdown(f"**Summary:** {row['summary'] if pd.notna(row['summary']) and row['summary'] else 'N/A'}")
                    st.markdown(f"**Original Feedback:** {row['feedback_text'] if pd.notna(row['feedback_text']) and row['feedback_text'] else 'N/A'}")
                    st.markdown("---")
else:
    st.write("No examples to display.")
st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='section-card'>", unsafe_allow_html=True)
st.subheader("Feedback Detail Table")
visible_columns = ["id", "timestamp", "source", "rating", "sentiment", "category", "summary", "feedback_text"]
table_df = filtered_df[visible_columns].copy() if total_feedback else pd.DataFrame(columns=visible_columns)

page_size = st.selectbox("Rows per page", [10, 25, 50, 100], index=1)
sort_column = st.selectbox("Sort by", visible_columns, index=0)
sort_order = st.radio("Sort order", ["Ascending", "Descending"], horizontal=True)
if not table_df.empty:
    table_df = table_df.sort_values(sort_column, ascending=(sort_order == "Ascending"), na_position="last")

page_count = max((len(table_df) - 1) // page_size + 1, 1)
page_number = st.number_input("Page", min_value=1, max_value=page_count, value=1, step=1)
start_idx = (page_number - 1) * page_size
end_idx = start_idx + page_size
st.caption(f"Showing rows {start_idx + 1} to {min(end_idx, len(table_df))} of {len(table_df)}")
st.dataframe(table_df.iloc[start_idx:end_idx], use_container_width=True, hide_index=True)
st.markdown("</div>", unsafe_allow_html=True)

st.caption("Dashboard built for leadership review and business intelligence workflows.")
