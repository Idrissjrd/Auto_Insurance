"""
Two-stage Claim Model
Predicts expected cost of claims using:
1) Classification: P(claim > 0)
2) Regression: log1p(amount) for positive claims
Saves: models, scaler, figures, features
"""
import warnings
warnings.filterwarnings("ignore")

import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

try:
    from sklearn.linear_model import LogisticRegression, LassoCV, lasso_path
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        roc_auc_score, mean_squared_error
    )
except ImportError as e:
    print(f"❌ Scikit-learn import failed: {e}")
    sys.exit(1)

# Project imports
try:
    from trustagence.engineering.load_data import load_data
    from trustagence.model_work.preprocessing import preprocess_data_for_modeling
except ImportError as e:
    print(f"❌ Project import failed: {e}")
    print(f"Details: {e}")
    sys.exit(1)

# ====== CONFIG ======
TARGET = "cost_claims_year"
RANDOM_STATE = 42
CV_FOLDS = 5

MODELS_DOCS_DIR = Path.cwd() / "src" / "trustagence" / "models_docs"
MODELS_DOCS_DIR.mkdir(exist_ok=True)

# ====== FUNCTIONS ======
def plot_lasso_path(X, y, label="severity"):
    alphas, coefs, _ = lasso_path(X, y, alphas=None, max_iter=5000)
    plt.figure(figsize=(8,6))
    for i in range(coefs.shape[0]):
        plt.plot(np.log10(alphas), coefs[i, :])
    plt.xlabel("log10(lambda)")
    plt.ylabel("Coefficient")
    plt.title(f"Lasso Coefficient Path ({label})")
    path_file = MODELS_DOCS_DIR / f"lasso_coef_path_{label}.png"
    plt.savefig(path_file)
    plt.close()
    print(f"✅ Saved lasso path: {path_file}")

def plot_cv_curve(lasso_cv, label="severity"):
    mse_mean = lasso_cv.mse_path_.mean(axis=1)
    plt.figure(figsize=(8,6))
    plt.plot(np.log10(lasso_cv.alphas_), mse_mean, marker="o", ms=3)
    plt.axvline(np.log10(lasso_cv.alpha_), linestyle="--", label=f"lambda.min={lasso_cv.alpha_:.4g}")
    plt.xlabel("log10(lambda)")
    plt.ylabel("MSE (CV)")
    plt.title(f"Lasso CV Curve ({label})")
    plt.legend()
    cv_file = MODELS_DOCS_DIR / f"lasso_cv_curve_{label}.png"
    plt.savefig(cv_file)
    plt.close()
    print(f"✅ Saved Lasso CV curve: {cv_file}")

def train_lasso_cv(X, y, label="severity"):
    plot_lasso_path(X, y, label)
    print("\n--- Training LassoCV ---")
    lasso_cv = LassoCV(cv=CV_FOLDS, random_state=RANDOM_STATE, n_alphas=100, max_iter=5000, n_jobs=-1)
    lasso_cv.fit(X, y)
    plot_cv_curve(lasso_cv, label)
    return lasso_cv

# ====== MAIN ======
def main():
    print("--- Starting Claim Modeling Process (Two-stage) ---")

    # Step 1: Load data
    base_df = load_data()
    if base_df is None or base_df.empty:
        print("❌ Failed to load base data. Exiting.")
        return
    print(f"Data loaded: {base_df.shape}")

    # Step 2: Preprocessing
    X_train, X_test, y_train_amt, y_test_amt, preprocessor, all_features = \
        preprocess_data_for_modeling(base_df, target_column=TARGET)

    if X_train is None or X_train.empty or y_train_amt.empty:
        print("❌ Preprocessing failed or resulted in empty data. Exiting.")
        return

    # Step 3: Classification stage
    print("\n--- Training Logistic Regression Classifier ---")
    y_train_flag = (y_train_amt > 0).astype(int)
    y_test_flag = (y_test_amt > 0).astype(int)

    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = LogisticRegression(class_weight="balanced", solver="saga", max_iter=5000, random_state=RANDOM_STATE)
    clf.fit(X_train_scaled, y_train_flag)
    y_prob_test = clf.predict_proba(X_test_scaled)[:, 1]
    auc = roc_auc_score(y_test_flag, y_prob_test)
    print(f"Classifier AUC: {auc:.4f}")

    # Step 4: Regression stage (positive claims only)
    print("\n--- Training Lasso Regression for Severity ---")
    train_pos_mask = y_train_amt > 0
    X_reg_train = scaler.transform(X_train.loc[train_pos_mask])
    y_reg_train = np.log1p(y_train_amt[train_pos_mask])
    reg_lasso = train_lasso_cv(X_reg_train, y_reg_train, label="severity")

    # Step 5: Expected cost
    y_amount_pred_all = np.expm1(reg_lasso.predict(X_test_scaled))
    expected_cost = y_prob_test * y_amount_pred_all
    rmse_expected = np.sqrt(mean_squared_error(y_test_amt, expected_cost))
    print(f"Expected-cost RMSE: {rmse_expected:.2f}")

    # Step 6: Save models
    print("\n--- Saving final models ---")
    joblib.dump(scaler, MODELS_DOCS_DIR / "scaler.joblib")
    joblib.dump(clf, MODELS_DOCS_DIR / "claim_classifier.joblib")
    joblib.dump(reg_lasso, MODELS_DOCS_DIR / "severity_lasso.joblib")
    print("✅ Models saved in:", MODELS_DOCS_DIR)

if __name__ == "__main__":
    main()

