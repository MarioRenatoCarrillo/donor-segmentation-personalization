import pandas as pd

# -----------------------------
# Load clustered dataset
# -----------------------------
df = pd.read_csv("data/donors_clustered.csv")

print("\nDataset Loaded")
print(df.shape)

# -----------------------------
# Numerical cluster summary
# -----------------------------
cluster_summary = (
    df.groupby("cluster")[
        [
            "recency_days",
            "donation_frequency",
            "total_donated",
            "avg_donation",
            "email_open_rate",
            "campaign_click_rate",
            "volunteer_hours",
            "income_estimate"
        ]
    ]
    .mean()
    .round(2)
)

print("\n==============================")
print("CLUSTER SUMMARY")
print("==============================")

print(cluster_summary)

# -----------------------------
# Cluster sizes
# -----------------------------
print("\n==============================")
print("CLUSTER COUNTS")
print("==============================")

print(df["cluster"].value_counts())

# -----------------------------
# Cluster percentages
# -----------------------------
print("\n==============================")
print("CLUSTER PERCENTAGES")
print("==============================")

cluster_pct = (
    df["cluster"]
    .value_counts(normalize=True)
    * 100
).round(2)

print(cluster_pct)

# -----------------------------
# Save summary
# -----------------------------
cluster_summary.to_csv(
    "reports/cluster_summary.csv"
)

print("\nCluster summary saved.")
