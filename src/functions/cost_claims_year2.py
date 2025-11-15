"""
Two-stage claim model (no hardcoded CSV path).
- Uses project functions: engineering() and preprocess_data_for_modeling()
- Step 1: classification -> P(claim > 0)
- Step 2: regression on positives -> predict log1p(amount) with LassoCV
- Combine: expected_cost = P * predicted_amount
Saves: figures and joblib models in working dir.
"""
import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LassoCV, lasso_path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    mean_squared_error, mean_absolute_error, r2_score
)

# Add project root (same pattern as your example)
ROOT_DIR = str(Path(__file__).resolve().parents[3])
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

try:
    # adapt these import paths to your project layout (as in your example)
    from trustagence.engineering.engineering import engineering
    from trustagence.model_work.preprocessing import preprocess_data_for_modeling
except ImportError as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

# ====== CONFIG ======
TARGET = "cost_claims_year"   # change to "premium" if you want to model premium instead
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

def run_lasso_path_and_cv(X, y, label="cost_claims"):
    """Compute lasso_path and LassoCV; save plots; return fitted LassoCV"""
    print("\n--- Calcul du chemin des coefficients (lasso_path) ---")
    # lasso_path expects dense or sparse; X should be scaled already
    alphas, coefs, _ = lasso_path(X, y, alphas=None, max_iter=5000)

    plt.figure(figsize=(8,6))
    for i in range(coefs.shape[0]):
        plt.plot(np.log10(alphas), coefs[i, :])
    plt.xlabel("log10(lambda)")
    plt.ylabel("Coefficient")
    plt.title(f"Chemin des coefficients — LASSO ({label})")
    plt.tight_layout()
    plt.savefig(f"lasso_coef_path_{label}.png")
    plt.close()

    print("\n--- Validation croisée (LassoCV) ---")
    lasso_cv = LassoCV(cv=CV_FOLDS, random_state=RANDOM_STATE, n_alphas=100, max_iter=5000, n_jobs=-1)
    lasso_cv.fit(X, y)

    lambda_min = lasso_cv.alpha_
    mse_path_mean = lasso_cv.mse_path_.mean(axis=1)
    best_idx = list(lasso_cv.alphas_).index(lambda_min)
    best_mse = float(mse_path_mean[best_idx])
    best_rmse = float(np.sqrt(best_mse))

    plt.figure(figsize=(8,6))
    plt.plot(np.log10(lasso_cv.alphas_), mse_path_mean, marker="o", ms=3)
    plt.axvline(np.log10(lambda_min), linestyle="--", label=f"lambda.min={lambda_min:.4g}")
    plt.xlabel("log10(lambda)")
    plt.ylabel("MSE (CV)")
    plt.title(f"Validation croisée — LASSO ({label})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"lasso_cv_curve_{label}.png")
    plt.close()

    print(f"\nLassoCV λ.min: {lambda_min:.6g}, best MSE: {best_mse:.6g}, best RMSE: {best_rmse:.6g}")
    return lasso_cv

def main():
    print("--- Two-stage claim modeling (no path) ---")

    # 1) Load via engineering()
    print("1️⃣ Chargement des données via engineering() ...")
    df = engineering()
    if df is None or df.empty:
        print("❌ Aucun data frame retourné par engineering().")
        return
    print(f"Data loaded: {df.shape}")

    # 2) Preprocessing (shared)
    print("2️⃣ Prétraitement via preprocess_data_for_modeling() ...")
    X_all, y_all = preprocess_data_for_modeling(df, target_column=TARGET)
    # preprocess_data_for_modeling should return DataFrame X and Series/array y
    if X_all is None or X_all.empty:
        print("❌ Preprocessing failed or returned empty X.")
        return
    if y_all is None or len(y_all) == 0:
        print("❌ Preprocessing failed or returned empty y.")
        return

    print(f"After preprocessing: X shape: {X_all.shape}, y length: {len(y_all)}")
    # create binary claim flag
    claim_flag = (y_all > 0).astype(int)

    # 3) train/test split (stratify by claim_flag)
    X_train_df, X_test_df, y_train_flag, y_test_flag, y_train_amt, y_test_amt = train_test_split(
        X_all, claim_flag, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=claim_flag
    )

    # 4) Standardize features (for Lasso we must standardize; for Logistic it's fine but keep consistent)
    print("3️⃣ Standardisation des features (avec mean=False si matrice sparse)...")
    scaler = StandardScaler(with_mean=False)
    X_train = scaler.fit_transform(X_train_df)
    X_test = scaler.transform(X_test_df)

    # 5) Stage 1: classification
    print("\n4️⃣ Stage 1: classification (claim occurrence) ...")
    clf = LogisticRegression(class_weight="balanced", solver="saga", max_iter=5000, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train_flag)
    y_prob_test = clf.predict_proba(X_test)[:, 1]
    y_pred_test = (y_prob_test >= 0.5).astype(int)

    auc = roc_auc_score(y_test_flag, y_prob_test)
    acc = accuracy_score(y_test_flag, y_pred_test)
    prec = precision_score(y_test_flag, y_pred_test, zero_division=0)
    rec = recall_score(y_test_flag, y_pred_test, zero_division=0)
    print(f"Classifier AUC: {auc:.4f} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f}")

    # 6) Stage 2: regression on positives (train only on positives)
    print("\n5️⃣ Stage 2: regression (severity) on positives ...")
    # subset training positives
    train_pos_mask = (y_train_amt > 0)
    X_reg_train_df = X_train_df.loc[train_pos_mask]
    y_reg_train = np.log1p(y_train_amt[train_pos_mask])   # log transform

    if len(y_reg_train) < 10:
        print("⚠️ Warning: very few positive cases in training; regression will be unstable.")

    # scale/regression uses same scaler pipeline: transform X_reg_train_df
    X_reg_train = scaler.transform(X_reg_train_df)

    # run lasso path + cv for regression
    reg_lasso = run_lasso_path_and_cv(X_reg_train, y_reg_train, label="severity")
    # reg_lasso is fitted on log1p target

    # Evaluate regression on positive test subset
    test_pos_mask = (y_test_amt > 0)
    if test_pos_mask.sum() > 0:
        X_reg_test_df = X_test_df.loc[test_pos_mask]
        X_reg_test = scaler.transform(X_reg_test_df)
        y_reg_test_true = y_test_amt[test_pos_mask]

        y_reg_pred_log = reg_lasso.predict(X_reg_test)
        y_reg_pred = np.expm1(y_reg_pred_log)

        rmse_reg = np.sqrt(mean_squared_error(y_reg_test_true, y_reg_pred))
        mae_reg = mean_absolute_error(y_reg_test_true, y_reg_pred)
        r2_reg = r2_score(y_reg_test_true, y_reg_pred)
        print(f"Regression (positives) RMSE: {rmse_reg:.2f} | MAE: {mae_reg:.2f} | R2: {r2_reg:.4f}")
    else:
        print("Aucun cas positif dans le test pour évaluer la régression.")

    # 7) Combine: expected cost for all test rows
    print("\n6️⃣ Calcul de l'expected cost sur l'ensemble test ...")
    # predict amount for ALL test rows (we can predict log1p for all rows then expm1)
    y_amount_pred_log_all = reg_lasso.predict(X_test)
    y_amount_pred_all = np.expm1(y_amount_pred_log_all)
    expected_cost = y_prob_test * y_amount_pred_all
    true_cost = y_test_amt

    rmse_expected = np.sqrt(mean_squared_error(true_cost, expected_cost))
    mae_expected = mean_absolute_error(true_cost, expected_cost)
    r2_expected = r2_score(true_cost, expected_cost)
    print(f"Expected-cost model - RMSE: {rmse_expected:.2f} | MAE: {mae_expected:.2f} | R2: {r2_expected:.4f}")

    # 8) Save models + scaler + some outputs
    joblib.dump(scaler, "scaler.joblib")
    joblib.dump(clf, "claim_classifier.joblib")
    joblib.dump(reg_lasso, "severity_lasso.joblib")
    print("\nSaved: scaler.joblib, claim_classifier.joblib, severity_lasso.joblib")
    print("Saved figures: lasso_coef_path_severity.png, lasso_cv_curve_severity.png")

    # 9) Quick examples
    print("\nExemples (premières lignes du test) :")
    for i in range(min(5, len(true_cost))):
        print(f"row {i}: true={true_cost[i]:.2f}, P(claim)={y_prob_test[i]:.3f}, amount_pred={y_amount_pred_all[i]:.2f}, expected={expected_cost[i]:.2f}")

if __name__ == "__main__":
    main()
