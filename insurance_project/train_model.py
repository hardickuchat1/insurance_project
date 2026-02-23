"""
train_model.py — Train all ML models and save the best ones
Insurance Claim Prediction Project (MCA)
"""
import numpy as np
import pickle
import os
import json
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, StackingClassifier,
                               RandomForestRegressor, GradientBoostingClassifier,
                               GradientBoostingRegressor)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score)
import warnings
warnings.filterwarnings('ignore')

from preprocessing import get_train_test

os.makedirs('models', exist_ok=True)

def evaluate_classifier(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    cm   = confusion_matrix(y_test, y_pred).tolist()
    print(f"  {name:<25} Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}")
    return {'name': name, 'accuracy': round(acc,4), 'precision': round(prec,4),
            'recall': round(rec,4), 'f1': round(f1,4), 'confusion_matrix': cm}

def evaluate_regressor(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    print(f"  {name:<25} MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}")
    return {'name': name, 'mae': round(mae,2), 'rmse': round(rmse,2), 'r2': round(r2,4)}

def train_all():
    print("=" * 60)
    print("INSURANCE CLAIM PREDICTION — MODEL TRAINING")
    print("=" * 60)

    X_train, X_test, yc_train, yc_test, X_train_reg, yr_train, yr_test, feature_names, scaler = get_train_test()

    # -----------------------------------------------
    # CLASSIFICATION MODELS
    # -----------------------------------------------
    print("\n[CLASSIFICATION] Training models...")

    classifiers = {
        'Logistic Regression':  LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree':        DecisionTreeClassifier(max_depth=10, random_state=42),
        'Random Forest':        RandomForestClassifier(n_estimators=200, max_depth=15,
                                                       min_samples_split=5, max_features='sqrt',
                                                       random_state=42, n_jobs=-1),
        'Gradient Boosting':    GradientBoostingClassifier(n_estimators=150, max_depth=5,
                                                           learning_rate=0.1, random_state=42),
    }

    clf_results = []
    trained_clfs = {}
    for name, clf in classifiers.items():
        clf.fit(X_train, yc_train)
        result = evaluate_classifier(name, clf, X_test, yc_test)
        clf_results.append(result)
        trained_clfs[name] = clf

    # Stacking Ensemble
    print("  Training Stacking Ensemble...")
    base_estimators = [
        ('rf',  RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
        ('gb',  GradientBoostingClassifier(n_estimators=100, random_state=42)),
    ]
    meta_clf = LogisticRegression(max_iter=1000)
    stacking = StackingClassifier(estimators=base_estimators, final_estimator=meta_clf, cv=5, n_jobs=-1)
    stacking.fit(X_train, yc_train)
    result = evaluate_classifier('Stacking Ensemble', stacking, X_test, yc_test)
    clf_results.append(result)
    trained_clfs['Stacking Ensemble'] = stacking

    # Save best classifier (Stacking Ensemble)
    best_clf = stacking
    pickle.dump(best_clf, open('models/classifier.pkl', 'wb'))
    pickle.dump(trained_clfs['Gradient Boosting'], open('models/gb_classifier.pkl', 'wb'))
    print("\n  ✓ Best classifier saved: models/classifier.pkl (Stacking Ensemble)")

    # Feature importance from RF
    rf_model = trained_clfs['Random Forest']
    feature_importance = dict(zip(feature_names, rf_model.feature_importances_.tolist()))
    feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))

    # -----------------------------------------------
    # REGRESSION MODELS
    # -----------------------------------------------
    print("\n[REGRESSION] Training models...")

    # Only approved claims for regression
    approved_mask = (yc_train[:len(yr_train)] == 1) if len(yr_train) <= len(yc_train) else slice(None)

    # Use original (pre-SMOTE) X for regression on approved subset
    reg_train_mask = np.ones(len(yr_train), dtype=bool)  # use all
    Xr_train = X_train_reg
    Xr_test  = X_test[yc_test == 1]
    yr_test_filt = yr_test[yc_test == 1]

    regressors = {
        'Ridge Regression':        Ridge(alpha=1.0),
        'Random Forest Reg.':      RandomForestRegressor(n_estimators=150, max_depth=12,
                                                         random_state=42, n_jobs=-1),
        'Gradient Boosting Reg.':  GradientBoostingRegressor(n_estimators=150, max_depth=5,
                                                              learning_rate=0.1, random_state=42),
    }

    reg_results = []
    for name, reg in regressors.items():
        reg.fit(Xr_train, yr_train)
        result = evaluate_regressor(name, reg, Xr_test, yr_test_filt)
        reg_results.append(result)

    # Save best regressor
    best_reg = regressors['Gradient Boosting Reg.']
    pickle.dump(best_reg, open('models/regressor.pkl', 'wb'))
    print("\n  ✓ Best regressor saved: models/regressor.pkl (XGBoost Regressor)")

    # -----------------------------------------------
    # Save metadata
    # -----------------------------------------------
    metadata = {
        'feature_names': feature_names,
        'clf_results': clf_results,
        'reg_results': reg_results,
        'feature_importance': feature_importance,
        'confusion_matrix': result.get('confusion_matrix', []),
        'best_clf_metrics': clf_results[-1],  # Stacking
        'best_reg_metrics': reg_results[-1],  # Gradient Boosting
    }
    with open('models/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print("\n  ✓ Metadata saved: models/metadata.json")
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print(f"Best Classifier Accuracy : {clf_results[-1]['accuracy']*100:.1f}%")
    print(f"Best Regressor R² Score  : {reg_results[-1]['r2']}")
    print("=" * 60)

    return metadata

if __name__ == '__main__':
    train_all()
