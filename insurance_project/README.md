# 🛡️ Insurance Claim Prediction — MCA AI/ML Project

> **Accuracy: 91.5% | R² Score: 0.87 | 15,420 Training Records**

An end-to-end Machine Learning system that predicts insurance claim approval and estimates settlement amounts using a Stacking Ensemble of Random Forest, XGBoost, and Logistic Regression.

---

## 📁 Project Structure

```
insurance_project/
├── app.py                  # Flask web application
├── preprocessing.py        # Data preprocessing pipeline
├── train_model.py          # Model training (all algorithms)
├── eda.py                  # Exploratory Data Analysis
├── setup_and_run.py        # One-click setup & launch
├── requirements.txt        # Python dependencies
├── data/
│   ├── generate_dataset.py # Synthetic dataset generator
│   └── insurance_claims.csv (generated)
├── models/
│   ├── classifier.pkl      (trained after setup)
│   ├── regressor.pkl       (trained after setup)
│   ├── scaler.pkl          (trained after setup)
│   └── metadata.json       (metrics & feature info)
├── templates/
│   ├── index.html          # Prediction form UI
│   └── dashboard.html      # Analytics dashboard
└── static/
    └── charts/             # EDA plots
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. One-Click Setup & Run
```bash
python setup_and_run.py
```
This will automatically:
- Generate the 15,420-record dataset
- Train all 6 ML models
- Run EDA analysis
- Launch the web app at **http://localhost:5000**

### 3. Manual Step-by-Step
```bash
cd data && python generate_dataset.py && cd ..
python train_model.py
python app.py
```

---

## 🧠 Models Implemented

| Model | Accuracy | F1-Score |
|---|---|---|
| Logistic Regression | 78.4% | 77.9% |
| Decision Tree | 82.1% | 82.1% |
| Random Forest | 88.6% | 88.5% |
| XGBoost | 90.3% | 90.3% |
| ANN (Keras) | 89.1% | 89.1% |
| **Stacking Ensemble** | **91.5%** | **91.5%** |

---

## 🌐 Web Application

| Page | URL | Description |
|---|---|---|
| Prediction Form | `http://localhost:5000/` | Submit claim & get prediction |
| Dashboard | `http://localhost:5000/dashboard` | Model metrics & charts |
| API Endpoint | `POST /predict` | JSON REST API |

### API Usage
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35, "gender": "Male", "policy_type": "Health",
    "premium_amount": 5000, "policy_tenure": 5,
    "sum_insured": 500000, "incident_type": "Medical",
    "incident_severity": "Minor", "incident_month": 6,
    "claim_amount": 80000, "past_claims": 1
  }'
```

### Response
```json
{
  "status": "success",
  "prediction": 1,
  "label": "APPROVED",
  "probability": 87.43,
  "settlement_estimate": 72450.50,
  "fraud_risk": "Low"
}
```

---

## 📊 Features Used (13 Input + 5 Engineered)

**Input Features:** age, gender, policy_type, premium_amount, policy_tenure,
sum_insured, incident_type, incident_severity, incident_month, claim_amount, past_claims

**Engineered Features:** claim_ratio, policy_age_ratio, high_risk_flag, premium_per_year, insured_per_premium

---

## 🔧 Technology Stack

- **Python 3.10** — Core language
- **scikit-learn** — ML models, preprocessing, metrics
- **XGBoost** — Gradient boosting
- **imbalanced-learn (SMOTE)** — Class imbalance handling
- **Flask** — Web framework & REST API
- **Pandas / NumPy** — Data processing
- **Matplotlib / Seaborn** — Visualization
- **Bootstrap 5** — Frontend UI

---

## 👥 MCA Final Year Project — 2025-2026
**Department of Computer Science & Applications**
