import numpy as np
import pandas as pd

# -----------------------------
# Reproducibility
# -----------------------------
np.random.seed(42)

# -----------------------------
# Number of donors
# -----------------------------
N = 5000

# -----------------------------
# Create imbalanced donor groups
# -----------------------------
segments = np.random.choice(
    ['low', 'mid', 'high', 'major'],
    size=N,
    p=[0.70, 0.20, 0.08, 0.02]
)

rows = []

# -----------------------------
# Generate donor behavior
# -----------------------------
for segment in segments:

    # LOW ENGAGEMENT DONORS
    if segment == 'low':

        recency_days = np.random.randint(180, 1000)
        donation_frequency = np.random.randint(1, 3)
        total_donated = np.random.uniform(10, 250)
        email_open_rate = np.random.uniform(0.01, 0.20)

    # MID ENGAGEMENT DONORS
    elif segment == 'mid':

        recency_days = np.random.randint(60, 180)
        donation_frequency = np.random.randint(3, 8)
        total_donated = np.random.uniform(250, 1500)
        email_open_rate = np.random.uniform(0.20, 0.50)

    # HIGH ENGAGEMENT DONORS
    elif segment == 'high':

        recency_days = np.random.randint(10, 60)
        donation_frequency = np.random.randint(8, 20)
        total_donated = np.random.uniform(1500, 6000)
        email_open_rate = np.random.uniform(0.50, 0.80)

    # MAJOR DONORS
    else:

        recency_days = np.random.randint(1, 30)
        donation_frequency = np.random.randint(5, 15)
        total_donated = np.random.uniform(6000, 50000)
        email_open_rate = np.random.uniform(0.60, 0.95)

    avg_donation = total_donated / max(donation_frequency, 1)

    row = {
        "donor_id": np.random.randint(100000, 999999),
        "recency_days": recency_days,
        "donation_frequency": donation_frequency,
        "total_donated": total_donated,
        "avg_donation": avg_donation,
        "email_open_rate": email_open_rate,
        "campaign_click_rate": np.random.uniform(0, 1),
        "volunteer_hours": np.random.uniform(0, 60),
        "age": np.random.randint(18, 80),
        "income_estimate": np.random.uniform(25000, 250000),
        "region": np.random.choice(
            ['Midwest', 'South', 'Northeast', 'West']
        ),
        "preferred_channel": np.random.choice(
            ['email', 'sms', 'phone']
        )
    }

    rows.append(row)

# -----------------------------
# Create dataframe
# -----------------------------
df = pd.DataFrame(rows)

# -----------------------------
# Add missing values
# -----------------------------
missing_email = df.sample(frac=0.10).index
missing_clicks = df.sample(frac=0.12).index
missing_income = df.sample(frac=0.08).index

df.loc[missing_email, "email_open_rate"] = np.nan
df.loc[missing_clicks, "campaign_click_rate"] = np.nan
df.loc[missing_income, "income_estimate"] = np.nan

# -----------------------------
# Add outliers
# -----------------------------
outlier_idx = df.sample(frac=0.01).index

df.loc[outlier_idx, "total_donated"] *= 10

# -----------------------------
# Add noisy behavior
# -----------------------------
noise_idx = df.sample(frac=0.05).index

df.loc[noise_idx, "email_open_rate"] = np.random.uniform(
    0,
    1,
    size=len(noise_idx)
)

# -----------------------------
# Save dataset
# -----------------------------
df.to_csv(
    "data/donors_synthetic.csv",
    index=False
)

print("Dataset created successfully.")
print(df.head())
print("\nDataset shape:")
print(df.shape)