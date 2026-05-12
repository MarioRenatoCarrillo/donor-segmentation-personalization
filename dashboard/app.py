import pandas as pd
import streamlit as st
import plotly.express as px

DATA_PATH = "data/donors_personalized.csv"

st.set_page_config(
    page_title="Donor Segmentation Dashboard",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Donor Segmentation & Personalization Dashboard")

st.markdown(
    """
    This dashboard summarizes donor segments created using K-Means clustering.
    Each segment is connected to a recommended engagement strategy.
    """
)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# Sidebar filters
st.sidebar.header("Filters")

segments = sorted(df["segment_name"].dropna().unique())

selected_segments = st.sidebar.multiselect(
    "Select donor segments",
    options=segments,
    default=segments
)

filtered_df = df[df["segment_name"].isin(selected_segments)]

# KPI cards
total_donors = len(filtered_df)
total_donations = filtered_df["total_donated"].sum()
avg_donation = filtered_df["avg_donation"].mean()
avg_open_rate = filtered_df["email_open_rate"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Donors", f"{total_donors:,}")
col2.metric("Total Donated", f"${total_donations:,.0f}")
col3.metric("Avg Donation", f"${avg_donation:,.2f}")
col4.metric("Avg Email Open Rate", f"{avg_open_rate:.1%}")

st.divider()

# Segment distribution
col1, col2 = st.columns(2)

with col1:
    st.subheader("Donor Count by Segment")
    segment_counts = (
        filtered_df["segment_name"]
        .value_counts()
        .reset_index()
    )
    segment_counts.columns = ["segment_name", "count"]

    fig = px.bar(
        segment_counts,
        x="segment_name",
        y="count",
        title="Donor Segment Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Total Donated by Segment")
    donation_summary = (
        filtered_df
        .groupby("segment_name")["total_donated"]
        .sum()
        .reset_index()
    )

    fig = px.bar(
        donation_summary,
        x="segment_name",
        y="total_donated",
        title="Donation Value by Segment"
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# Engagement metrics
st.subheader("Average Engagement Metrics by Segment")

engagement_summary = (
    filtered_df
    .groupby("segment_name")[
        [
            "email_open_rate",
            "campaign_click_rate",
            "volunteer_hours",
            "donation_frequency",
            "recency_days"
        ]
    ]
    .mean()
    .round(2)
    .reset_index()
)

st.dataframe(engagement_summary, use_container_width=True)

st.divider()

# Strategy section
st.subheader("Recommended Strategy by Segment")

strategy_table = (
    filtered_df[
        [
            "segment_name",
            "recommended_strategy"
        ]
    ]
    .drop_duplicates()
    .sort_values("segment_name")
)

st.dataframe(strategy_table, use_container_width=True)

st.divider()

# Donor explorer
st.subheader("Donor Explorer")

columns_to_show = [
    "donor_id",
    "segment_name",
    "recency_days",
    "donation_frequency",
    "total_donated",
    "avg_donation",
    "email_open_rate",
    "campaign_click_rate",
    "volunteer_hours",
    "preferred_channel",
    "recommended_strategy"
]

st.dataframe(
    filtered_df[columns_to_show].head(100),
    use_container_width=True
)
