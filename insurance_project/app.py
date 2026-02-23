"""
app.py — Flask Web Application
Insurance Claim Prediction System (MCA Project)
"""
from flask import Flask, render_template, request, jsonify
import pickle
import json
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load models and metadata
def load_models():
    clf     = pickle.load(open('models/classifier.pkl', 'rb'))
    reg     = pickle.load(open('models/regressor.pkl', 'rb'))
    scaler  = pickle.load(open('models/scaler.pkl', 'rb'))
    with open('models/metadata.json') as f:
        meta = json.load(f)
    return clf, reg, scaler, meta

clf, reg, scaler, meta = load_models()

def prepare_input(form_data):
    """Convert raw form input to model-ready feature vector."""
    age              = int(form_data['age'])
    premium_amount   = float(form_data['premium_amount'])
    policy_tenure    = int(form_data['policy_tenure'])
    sum_insured      = float(form_data['sum_insured'])
    claim_amount     = float(form_data['claim_amount'])
    past_claims      = int(form_data['past_claims'])
    incident_month   = int(form_data['incident_month'])
    gender           = form_data['gender']
    policy_type      = form_data['policy_type']
    incident_type    = form_data['incident_type']
    incident_severity= form_data['incident_severity']

    # Feature engineering (match preprocessing.py)
    claim_ratio         = claim_amount / (sum_insured + 1)
    policy_age_ratio    = policy_tenure / (age + 1)
    high_risk_flag      = 1 if past_claims > 3 else 0
    premium_per_year    = premium_amount * 12
    insured_per_premium = sum_insured / (premium_amount + 1)

    # Build base row
    row = {
        'age': age, 'premium_amount': premium_amount, 'policy_tenure': policy_tenure,
        'sum_insured': sum_insured, 'incident_month': incident_month,
        'claim_amount': claim_amount, 'past_claims': past_claims,
        'claim_ratio': claim_ratio, 'policy_age_ratio': policy_age_ratio,
        'high_risk_flag': high_risk_flag, 'premium_per_year': premium_per_year,
        'insured_per_premium': insured_per_premium,
        # One-hot encoded cols (drop_first=True means Male, Life, Accident, Minor as base)
        'gender_Male':           1 if gender == 'Male' else 0,
        'gender_Other':          1 if gender == 'Other' else 0,
        'policy_type_Health':    1 if policy_type == 'Health' else 0,
        'policy_type_Life':      1 if policy_type == 'Life' else 0,
        'policy_type_Property':  1 if policy_type == 'Property' else 0,
        'incident_type_Fire':    1 if incident_type == 'Fire' else 0,
        'incident_type_Medical': 1 if incident_type == 'Medical' else 0,
        'incident_type_Theft':   1 if incident_type == 'Theft' else 0,
        'incident_severity_Minor':      1 if incident_severity == 'Minor' else 0,
        'incident_severity_Total Loss': 1 if incident_severity == 'Total Loss' else 0,
    }

    feature_names = meta['feature_names']
    X = pd.DataFrame([row])
    # Align to trained feature names
    for col in feature_names:
        if col not in X.columns:
            X[col] = 0
    X = X[feature_names]

    # Scale
    X_scaled = scaler.transform(X)
    return X_scaled

@app.route('/')
def index():
    return render_template('index.html', meta=meta)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        X = prepare_input(data)

        # Classification
        prediction = int(clf.predict(X)[0])
        probability = float(clf.predict_proba(X)[0][1])

        # Regression (estimate settlement if approved)
        settlement_estimate = 0.0
        if prediction == 1:
            settlement_estimate = float(reg.predict(X)[0])
            settlement_estimate = max(0, settlement_estimate)

        # Fraud risk score (simple heuristic)
        claim_ratio = float(data['claim_amount']) / (float(data['sum_insured']) + 1)
        fraud_risk = 'Low'
        if claim_ratio > 0.7 or int(data['past_claims']) > 4:
            fraud_risk = 'High'
        elif claim_ratio > 0.4 or int(data['past_claims']) > 2:
            fraud_risk = 'Medium'

        return jsonify({
            'status': 'success',
            'prediction': prediction,
            'label': 'APPROVED' if prediction == 1 else 'REJECTED',
            'probability': round(probability * 100, 2),
            'settlement_estimate': round(settlement_estimate, 2),
            'fraud_risk': fraud_risk,
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html', meta=meta)

@app.route('/api/metrics')
def api_metrics():
    return jsonify(meta)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
