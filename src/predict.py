import pandas as pd
import joblib

FEATURES = [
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

CLUSTER_NAMES = {
    0: "At-Risk Donors",
    1: "Mid-Level Supporters",
    2: "High Engagement Donors",
    3: "Major Donors"
}

STRATEGY_MAP = {
    "At-Risk Donors": "Launch re-engagement campaigns with personalized impact stories and reminders.",
    "Mid-Level Supporters": "Increase donor engagement through recurring donation programs and targeted campaigns.",
    "High Engagement Donors": "Provide exclusive updates, recognition, and volunteer opportunities to maintain loyalty.",
    "Major Donors": "Focus on relationship management, executive outreach, and high-impact reporting."
}

def predict_batch(input_path, output_path):
    model = joblib.load("models/donor_kmeans.pkl")
    scaler = joblib.load("models/scaler.pkl")
    imputer = joblib.load("models/imputer.pkl")

    df = pd.read_csv(input_path)

    X = df[FEATURES]

    X_imputed = imputer.transform(X)
    X_scaled = scaler.transform(X_imputed)

    df["cluster"] = model.predict(X_scaled)
    df["segment_name"] = df["cluster"].map(CLUSTER_NAMES)
    df["recommended_strategy"] = df["segment_name"].map(STRATEGY_MAP)

    df.to_csv(output_path, index=False)

    print(f"Batch predictions saved to {output_path}")
    print(df[["donor_id", "cluster", "segment_name", "recommended_strategy"]])

if __name__ == "__main__":
    predict_batch(
        input_path="data/new_donors.csv",
        output_path="data/new_donors_scored.csv"
    )
