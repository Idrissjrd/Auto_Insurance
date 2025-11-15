"""
Two-stage Claim Model (LightGBM)
1) Classification: probabilité d'avoir un sinistre
2) Régression: sévérité du sinistre (log-transformée)
"""

import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error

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
RANDOM_STATE = 42   # graine aléatoire pour reproductibilité
CV_FOLDS = 5

MODELS_DOCS_DIR = Path.cwd() / "src" / "trustagence" / "models_docs"
MODELS_DOCS_DIR.mkdir(exist_ok=True)


def main():
    print("--- Starting Claim Modeling Process (LightGBM Two-stage) ---")

    # 1️⃣ Load data
    df = load_data()
    if df is None or df.empty:
        print("❌ No data returned by load_data(). Exiting.")
        return
    print(f"Data loaded: {df.shape}")

    # 2️⃣ Preprocessing
    X_train, X_test, y_train_amt, y_test_amt, preprocessor, all_features = \
        preprocess_data_for_modeling(df, target_column=TARGET)

    if X_train is None or X_train.empty or y_train_amt.empty:
        print("❌ Preprocessing failed or resulted in empty data. Exiting.")
        return

    # Création du flag binaire (claim > 0)
    y_train_flag = (y_train_amt > 0).astype(int)
    y_test_flag = (y_test_amt > 0).astype(int)

    # 3️⃣ Classification stage
    print("\n--- Training LightGBM Classifier ---")
    clf = LGBMClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_estimators=200
    )
    clf.fit(X_train, y_train_flag)
    y_prob_test = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test_flag, y_prob_test)
    print(f"Classifier AUC: {auc:.4f}")

    # 4️⃣ Regression stage (positive claims only)
    print("\n--- Training LightGBM Regressor for Severity ---")
    train_pos_mask = y_train_amt > 0
    X_reg_train = X_train.loc[train_pos_mask]
    y_reg_train = np.log1p(y_train_amt[train_pos_mask])

    reg = LGBMRegressor(random_state=RANDOM_STATE, n_estimators=300)
    reg.fit(X_reg_train, y_reg_train)

    # 5️⃣ Expected cost
    y_amount_pred_all = np.expm1(reg.predict(X_test))
    expected_cost = y_prob_test * y_amount_pred_all

    rmse_expected = np.sqrt(mean_squared_error(y_test_amt, expected_cost))
    mae_expected = mean_absolute_error(y_test_amt, expected_cost)

    print(f"Expected-cost RMSE: {rmse_expected:.2f}")
    print(f"Expected-cost MAE: {mae_expected:.2f}")

    # 6️⃣ Save models
    print("\n--- Saving final models ---")
    joblib.dump(clf, MODELS_DOCS_DIR / "claim_classifier_lightgbm.joblib")
    joblib.dump(reg, MODELS_DOCS_DIR / "severity_regressor_lightgbm.joblib")
    joblib.dump(preprocessor, MODELS_DOCS_DIR / "preprocessor_lightgbm.joblib")
    print("✅ Models saved in:", MODELS_DOCS_DIR)


# 🚀 Bloc d’exécution
if __name__ == "__main__":
    main()
