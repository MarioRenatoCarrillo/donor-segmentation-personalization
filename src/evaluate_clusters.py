import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv("data/donors_synthetic.csv")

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
# Preprocess data
# -----------------------------
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# -----------------------------
# Evaluate different k values
# -----------------------------
k_values = range(2, 11)

inertias = []
silhouette_scores = []

for k in k_values:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    inertias.append(kmeans.inertia_)
    silhouette_scores.append(
        silhouette_score(X_scaled, labels)
    )

# -----------------------------
# Print results
# -----------------------------
results = pd.DataFrame({
    "k": list(k_values),
    "inertia": inertias,
    "silhouette_score": silhouette_scores
})

print("\nCluster Evaluation Results")
print(results)

results.to_csv("reports/cluster_evaluation.csv", index=False)

# -----------------------------
# Elbow plot
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(k_values, inertias, marker="o")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal k")
plt.grid(True)
plt.savefig("reports/elbow_method.png")
plt.close()

# -----------------------------
# Silhouette plot
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(k_values, silhouette_scores, marker="o")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score by Number of Clusters")
plt.grid(True)
plt.savefig("reports/silhouette_scores.png")
plt.close()

print("\nEvaluation saved to reports/")
print("Generated:")
print("- reports/cluster_evaluation.csv")
print("- reports/elbow_method.png")
print("- reports/silhouette_scores.png")
