"""
preprocessing.py — Data Preprocessing Pipeline
Insurance Claim Prediction Project (MCA)
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
import pickle
import os

def load_data(filepath='data/insurance_claims.csv'):
    return pd.read_csv(filepath)

def preprocess_data(df, scaler=None, fit_scaler=True):
    df = df.copy()
    if 'incident_date' in df.columns:
        df = df.drop('incident_date', axis=1)

    # Impute numeric missing values
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())

    # Outlier capping
    for col in ['claim_amount', 'premium_amount', 'sum_insured']:
        if col in df.columns:
            df[col] = df[col].clip(df[col].quantile(0.01), df[col].quantile(0.99))

    # Feature engineering
    df['claim_ratio']         = df['claim_amount'] / (df['sum_insured'] + 1)
    df['policy_age_ratio']    = df['policy_tenure'] / (df['age'] + 1)
    df['high_risk_flag']      = (df['past_claims'] > 3).astype(int)
    df['premium_per_year']    = df['premium_amount'] * 12
    df['insured_per_premium'] = df['sum_insured'] / (df['premium_amount'] + 1)

    # Encoding
    cat_cols = [c for c in ['gender', 'policy_type', 'incident_type', 'incident_severity'] if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Final fillna sweep
    df = df.fillna(0)

    y_class = df['claim_status'].values.astype(int)
    y_reg   = df['settlement_amount'].values.astype(float)
    X = df.drop(['claim_status', 'settlement_amount'], axis=1)
    feature_names = list(X.columns)
    X_arr = X.values.astype(float)

    if fit_scaler:
        scaler = StandardScaler()
        X_arr = scaler.fit_transform(X_arr)
        os.makedirs('models', exist_ok=True)
        pickle.dump(scaler, open('models/scaler.pkl', 'wb'))
    else:
        X_arr = scaler.transform(X_arr)

    return X_arr, y_class, y_reg, feature_names, scaler


def get_train_test(filepath='data/insurance_claims.csv'):
    df = load_data(filepath)
    X, y_class, y_reg, feature_names, scaler = preprocess_data(df)

    X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
        X, y_class, y_reg, test_size=0.2, stratify=y_class, random_state=42
    )

    # Balance classes via oversampling
    idx_maj = np.where(yc_train == 1)[0]
    idx_min = np.where(yc_train == 0)[0]
    smaller, larger = (idx_min, idx_maj) if len(idx_min) < len(idx_maj) else (idx_maj, idx_min)
    idx_up = resample(smaller, replace=True, n_samples=len(larger), random_state=42)
    idx_bal = np.concatenate([larger, idx_up])
    np.random.seed(42); np.random.shuffle(idx_bal)
    X_train_bal  = X_train[idx_bal]
    yc_train_bal = yc_train[idx_bal]

    print(f"Train size (balanced): {X_train_bal.shape[0]}")
    print(f"Test size: {X_test.shape[0]}")
    print(f"Features: {len(feature_names)}")
    return X_train_bal, X_test, yc_train_bal, yc_test, X_train, yr_train, yr_test, feature_names, scaler


if __name__ == '__main__':
    get_train_test()
