import os
import json
import joblib
import pandas as pd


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


def model_fn(model_dir):
    model = joblib.load(os.path.join(model_dir, "donor_kmeans.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    imputer = joblib.load(os.path.join(model_dir, "imputer.pkl"))

    return {
        "model": model,
        "scaler": scaler,
        "imputer": imputer
    }


def input_fn(request_body, content_type):
    if content_type == "application/json":
        data = json.loads(request_body)

        if isinstance(data, dict):
            return pd.DataFrame([data])

        if isinstance(data, list):
            return pd.DataFrame(data)

    raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_data, artifacts):
    X = input_data[FEATURES]

    X_imputed = artifacts["imputer"].transform(X)
    X_scaled = artifacts["scaler"].transform(X_imputed)

    clusters = artifacts["model"].predict(X_scaled)

    results = []

    for cluster in clusters:
        cluster = int(cluster)
        segment_name = CLUSTER_NAMES[cluster]
        strategy = STRATEGY_MAP[segment_name]

        results.append({
            "cluster": cluster,
            "segment_name": segment_name,
            "recommended_strategy": strategy
        })

    return results


def output_fn(prediction, accept):
    if accept == "application/json":
        return json.dumps(prediction), accept

    raise ValueError(f"Unsupported accept type: {accept}")
