"""
Insurance Claims Dataset Generator
Generates synthetic dataset based on the project specification
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

random.seed(42)
np.random.seed(42)

N = 15420

policy_types = ['Life', 'Health', 'Auto', 'Property']
incident_types = ['Accident', 'Theft', 'Fire', 'Medical']
incident_severities = ['Minor', 'Major', 'Total Loss']
genders = ['Male', 'Female', 'Other']

ages = np.random.randint(21, 70, N)
genders_col = np.random.choice(genders, N, p=[0.52, 0.45, 0.03])
policy_type_col = np.random.choice(policy_types, N, p=[0.25, 0.30, 0.30, 0.15])
premium_amount = np.random.randint(1000, 15000, N)
policy_tenure = np.random.randint(1, 20, N)
sum_insured = np.random.randint(100000, 2000000, N)
incident_type_col = np.random.choice(incident_types, N, p=[0.35, 0.20, 0.15, 0.30])
incident_severity_col = np.random.choice(incident_severities, N, p=[0.50, 0.35, 0.15])
past_claims = np.random.poisson(1.2, N)
past_claims = np.clip(past_claims, 0, 8)

base_date = datetime(2020, 1, 1)
incident_dates = [base_date + timedelta(days=random.randint(0, 1460)) for _ in range(N)]
incident_months = [d.month for d in incident_dates]
incident_date_str = [d.strftime('%Y-%m-%d') for d in incident_dates]

# Claim amount ~ 5-60% of sum insured depending on severity
severity_factor = {'Minor': (0.05, 0.20), 'Major': (0.20, 0.50), 'Total Loss': (0.50, 0.95)}
claim_amounts = []
for i in range(N):
    low, high = severity_factor[incident_severity_col[i]]
    ca = sum_insured[i] * np.random.uniform(low, high)
    claim_amounts.append(round(ca, 2))
claim_amounts = np.array(claim_amounts)

# Claim status logic: higher past_claims, high claim_ratio => more likely rejected
claim_ratio = claim_amounts / sum_insured
fraud_score = (
    0.3 * (past_claims / 8) +
    0.25 * (claim_ratio) +
    0.15 * (incident_severity_col == 'Total Loss').astype(int) +
    0.10 * (ages < 25).astype(int) +
    0.10 * (policy_tenure < 2).astype(int) +
    0.10 * np.random.rand(N)
)
claim_status = (fraud_score < 0.45).astype(int)  # ~60% approved

# Settlement amount (slightly less than claimed for approved, 0 for rejected)
settlement_amounts = []
for i in range(N):
    if claim_status[i] == 1:
        settlement = claim_amounts[i] * np.random.uniform(0.75, 1.0)
    else:
        settlement = 0.0
    settlement_amounts.append(round(settlement, 2))

df = pd.DataFrame({
    'age': ages,
    'gender': genders_col,
    'policy_type': policy_type_col,
    'premium_amount': premium_amount,
    'policy_tenure': policy_tenure,
    'sum_insured': sum_insured,
    'incident_type': incident_type_col,
    'incident_severity': incident_severity_col,
    'incident_date': incident_date_str,
    'incident_month': incident_months,
    'claim_amount': claim_amounts,
    'past_claims': past_claims,
    'claim_status': claim_status,
    'settlement_amount': settlement_amounts
})

# Introduce ~3% missing values
for col in ['premium_amount', 'policy_tenure', 'past_claims']:
    mask = np.random.rand(N) < 0.03
    df.loc[mask, col] = np.nan

df.to_csv('insurance_claims.csv', index=False)
print(f"Dataset generated: {N} records")
print(f"Approved: {df['claim_status'].sum()} ({df['claim_status'].mean()*100:.1f}%)")
print(f"Rejected: {(1-df['claim_status']).sum()} ({(1-df['claim_status'].mean())*100:.1f}%)")
print(df.head())
