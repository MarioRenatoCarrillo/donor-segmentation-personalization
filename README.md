# ❤️ Donor Segmentation & Personalization Platform

Production-style donor segmentation and personalization platform using Python, K-Means clustering, FastAPI, Streamlit, Docker, and AWS-ready ML deployment workflows.

---

# 📌 Business Problem

Nonprofit organizations often use broad communication strategies across all donors, despite donor behavior varying significantly across engagement levels, donation frequency, and giving capacity.

The objective of this project was to:

- Segment donors based on behavioral patterns
- Identify high-value and at-risk donor groups
- Recommend personalized engagement strategies
- Create production-ready ML workflows for real-time inference

---

# 🚀 Project Highlights

✅ Synthetic donor behavior simulation with realistic imbalance, missing values, and outliers

✅ Exploratory Data Analysis (EDA)

✅ Missing value handling and preprocessing pipelines

✅ K-Means clustering for donor segmentation

✅ Elbow Method + Silhouette Score cluster evaluation

✅ Business strategy recommendation engine

✅ Streamlit dashboard for executive reporting

✅ Batch donor scoring pipeline

✅ Real-time inference API with FastAPI

✅ Dockerized deployment workflow

✅ AWS SageMaker deployment-ready structure

---

# 🧠 Machine Learning Workflow

## 1. Data Generation

Synthetic donor data was intentionally designed to simulate:

- Imbalanced donor populations
- Missing engagement fields
- Outliers in donation behavior
- Noisy donor activity patterns

Features include:

- Recency
- Donation frequency
- Total donated
- Average donation
- Email engagement
- Campaign click rates
- Volunteer activity
- Income estimates

---

## 2. Data Preprocessing

The pipeline includes:

- Median imputation for numerical missing values
- Feature scaling using StandardScaler
- Production-ready preprocessing persistence using joblib

---

## 3. Clustering

K-Means clustering was used to identify behavioral donor groups.

Cluster validation included:

- Elbow Method
- Silhouette Score analysis

---

# 🎯 Donor Segments

| Segment | Description |
|---|---|
| At-Risk Donors | Low engagement and infrequent giving |
| Mid-Level Supporters | Moderate engagement and recurring donations |
| High Engagement Donors | Highly active and loyal supporters |
| Major Donors | High-value donors with strong engagement |

---

# 💡 Personalized Engagement Strategies

| Segment | Recommended Strategy |
|---|---|
| At-Risk Donors | Re-engagement campaigns and impact reminders |
| Mid-Level Supporters | Recurring donation programs and campaign targeting |
| High Engagement Donors | Exclusive updates and recognition programs |
| Major Donors | Executive outreach and relationship management |

---

# 📊 Dashboard

The Streamlit dashboard includes:

- Donor segment distribution
- Donation value analysis
- Engagement metrics
- Strategy recommendations
- Interactive donor exploration

---

# ⚡ API Inference

FastAPI endpoints allow real-time donor scoring.

Example prediction response:

```json
{
  "cluster": 2,
  "segment_name": "High Engagement Donors",
  "recommended_strategy": "Provide exclusive updates and recognition opportunities."
}
