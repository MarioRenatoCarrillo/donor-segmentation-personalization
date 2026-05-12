from fastapi import FastAPI
import pandas as pd
import joblib

app = FastAPI(
    title="Donor Segmentation API"
)

# -----------------------------
# Load artifacts
# -----------------------------
model = joblib.load("models/donor_kmeans.pkl")
scaler = joblib.load("models/scaler.pkl")
imputer = joblib.load("models/imputer.pkl")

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
# Health check
# -----------------------------
@app.get("/")
def home():
    return {
        "message": "Donor Segmentation API Running"
    }

# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
def predict(data: dict):

    df = pd.DataFrame([data])

    X = df[FEATURES]

    X_imputed = imputer.transform(X)
    X_scaled = scaler.transform(X_imputed)

    cluster = int(model.predict(X_scaled)[0])

    segment_name = CLUSTER_NAMES[cluster]

    strategy = STRATEGY_MAP[segment_name]

    return {
        "cluster": cluster,
        "segment_name": segment_name,
        "recommended_strategy": strategy
    }
