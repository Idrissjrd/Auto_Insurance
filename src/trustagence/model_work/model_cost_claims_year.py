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
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

try:
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression, LassoCV, lasso_path
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        roc_auc_score, accuracy_score, precision_score, recall_score,
        mean_squared_error, mean_absolute_error, r2_score
    )
except ImportError as e:
    print(f"❌ Scikit-learn import failed: {e}")
    sys.exit(1)

# Project imports
try:
    from trustagence.engineering.engineering import engineering
    from trustagence.model_work.preprocessing import preprocess_data_for_modeling
except ImportError as e:
    print(f"❌ Project import failed: {e}")
    sys.exit(1)

# ====== CONFIG ======
TARGET = "cost_claims_year"
RANDOM_STATE = 42
TEST_SIZE = 0.2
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

def main():
    print("--- Two-stage Claim Modeling ---")
    
    # 1️⃣ Load data
    df = engineering()
    if df is None or df.empty:
        print("❌ No data returned by engineering(). Exiting.")
        return
    print(f"Data loaded: {df.shape}")

    # 2️⃣ Preprocessing
    result = preprocess_data_for_modeling(df, target_column=TARGET)
    print("Résultat preprocess_data_for_modeling:", type(result), len(result) if hasattr(result, "__len__") else result)

    X_all, y_all = preprocess_data_for_modeling(df, target_column=TARGET)
    if X_all is None or y_all is None:
        print("❌ Preprocessing failed. Exiting.")
        return
    claim_flag = (y_all > 0).astype(int)

    # 3️⃣ Train/test split
    X_train_df, X_test_df, y_train_flag, y_test_flag, y_train_amt, y_test_amt = train_test_split(
        X_all, claim_flag, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=claim_flag
    )

    # 4️⃣ Standardize
    scaler = StandardScaler(with_mean=False)
    X_train = scaler.fit_transform(X_train_df)
    X_test = scaler.transform(X_test_df)

    # 5️⃣ Classification stage
    clf = LogisticRegression(class_weight="balanced", solver="saga", max_iter=5000, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train_flag)
    y_prob_test = clf.predict_proba(X_test)[:,1]
    y_pred_test = (y_prob_test >= 0.5).astype(int)
    auc = roc_auc_score(y_test_flag, y_prob_test)
    print(f"Classifier AUC: {auc:.4f}")

    # 6️⃣ Regression stage (positive claims)
    train_pos_mask = y_train_amt > 0
    X_reg_train = scaler.transform(X_train_df.loc[train_pos_mask])
    y_reg_train = np.log1p(y_train_amt[train_pos_mask])
    reg_lasso = train_lasso_cv(X_reg_train, y_reg_train, label="severity")

    # 7️⃣ Expected cost
    y_amount_pred_all = np.expm1(reg_lasso.predict(X_test))
    expected_cost = y_prob_test * y_amount_pred_all
    rmse_expected = np.sqrt(mean_squared_error(y_test_amt, expected_cost))
    print(f"Expected-cost RMSE: {rmse_expected:.2f}")

    # 8️⃣ Save models
    joblib.dump(scaler, MODELS_DOCS_DIR / "scaler.joblib")
    joblib.dump(clf, MODELS_DOCS_DIR / "claim_classifier.joblib")
    joblib.dump(reg_lasso, MODELS_DOCS_DIR / "severity_lasso.joblib")
    print("✅ Models saved in:", MODELS_DOCS_DIR)

if __name__ == "__main__":
    main()
