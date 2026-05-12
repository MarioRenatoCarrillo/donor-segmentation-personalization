import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv("data/donors_synthetic.csv")

print("\nDataset Loaded")
print(df.shape)

# -----------------------------
# Select features
# -----------------------------
features = [
    "recency_days",
    "donation_frequency",
    "total_donated",
    "avg_donation",
    "email_open_rate",
    "campaign_click_rate",
    "volunteer_hours",
    "age",
    "income_estimate"
]

X = df[features]

# -----------------------------
# Handle missing values
# -----------------------------
imputer = SimpleImputer(strategy="median")

X_imputed = imputer.fit_transform(X)

print("\nMissing values handled.")

# -----------------------------
# Feature scaling
# -----------------------------
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_imputed)

print("\nFeatures scaled.")

# -----------------------------
# Train K-Means
# -----------------------------
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

kmeans.fit(X_scaled)

print("\nK-Means training completed.")

# -----------------------------
# Assign clusters
# -----------------------------
df["cluster"] = kmeans.labels_

print("\nCluster distribution:")
print(df["cluster"].value_counts())

# -----------------------------
# Save outputs
# -----------------------------
joblib.dump(kmeans, "models/donor_kmeans.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(imputer, "models/imputer.pkl")

print("\nArtifacts saved.")

# -----------------------------
# Save clustered dataset
# -----------------------------
df.to_csv(
    "data/donors_clustered.csv",
    index=False
)

print("\nClustered dataset saved.")
