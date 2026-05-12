import pandas as pd

# -----------------------------
# Load clustered data
# -----------------------------
df = pd.read_csv("data/donors_clustered.csv")

# -----------------------------
# Business segment names
# -----------------------------
cluster_names = {
    0: "At-Risk Donors",
    1: "Mid-Level Supporters",
    2: "High Engagement Donors",
    3: "Major Donors"
}

# -----------------------------
# Engagement strategies
# -----------------------------
strategy_map = {
    "At-Risk Donors":
        "Launch re-engagement campaigns with personalized impact stories and reminders.",

    "Mid-Level Supporters":
        "Increase donor engagement through recurring donation programs and targeted campaigns.",

    "High Engagement Donors":
        "Provide exclusive updates, recognition, and volunteer opportunities to maintain loyalty.",

    "Major Donors":
        "Focus on relationship management, executive outreach, and high-impact reporting."
}

# -----------------------------
# Apply mappings
# -----------------------------
df["segment_name"] = df["cluster"].map(cluster_names)

df["recommended_strategy"] = (
    df["segment_name"]
    .map(strategy_map)
)

# -----------------------------
# Preview results
# -----------------------------
print("\nSEGMENT COUNTS")
print(df["segment_name"].value_counts())

print("\nSAMPLE OUTPUT")
print(
    df[
        [
            "donor_id",
            "cluster",
            "segment_name",
            "recommended_strategy"
        ]
    ].head()
)

# -----------------------------
# Save enriched dataset
# -----------------------------
df.to_csv(
    "data/donors_personalized.csv",
    index=False
)

print("\nPersonalized donor dataset saved.")
