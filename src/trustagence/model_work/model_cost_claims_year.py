def main():
    print("--- Two-stage Claim Modeling ---")
    
    # 1️⃣ Load data
    df = engineering()
    if df is None or df.empty:
        print("❌ No data returned by engineering(). Exiting.")
        return
    print(f"Data loaded: {df.shape}")

    # 2️⃣ Preprocessing
    X_train_df, X_test_df, y_train_amt, y_test_amt, preprocessor, feature_names = preprocess_data_for_modeling(
        df, target_column=TARGET
    )
    if X_train_df is None or y_train_amt is None:
        print("❌ Preprocessing failed. Exiting.")
        return

    # Création du flag binaire (claim > 0)
    y_train_flag = (y_train_amt > 0).astype(int)
    y_test_flag = (y_test_amt > 0).astype(int)

    # 3️⃣ Standardize
    scaler = StandardScaler(with_mean=False)
    X_train = scaler.fit_transform(X_train_df)
    X_test = scaler.transform(X_test_df)

    # 4️⃣ Classification stage
    clf = LogisticRegression(class_weight="balanced", solver="saga", max_iter=5000, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train_flag)
    y_prob_test = clf.predict_proba(X_test)[:, 1]
    y_pred_test = (y_prob_test >= 0.5).astype(int)
    auc = roc_auc_score(y_test_flag, y_prob_test)
    print(f"Classifier AUC: {auc:.4f}")

    # 5️⃣ Regression stage (positive claims)
    train_pos_mask = y_train_amt > 0
    X_reg_train = scaler.transform(X_train_df.loc[train_pos_mask])
    y_reg_train = np.log1p(y_train_amt[train_pos_mask])
    reg_lasso = train_lasso_cv(X_reg_train, y_reg_train, label="severity")

    # 6️⃣ Expected cost
    y_amount_pred_all = np.expm1(reg_lasso.predict(X_test))
    expected_cost = y_prob_test * y_amount_pred_all
    rmse_expected = np.sqrt(mean_squared_error(y_test_amt, expected_cost))
    print(f"Expected-cost RMSE: {rmse_expected:.2f}")

    # 7️⃣ Save models
    joblib.dump(scaler, MODELS_DOCS_DIR / "scaler.joblib")
    joblib.dump(clf, MODELS_DOCS_DIR / "claim_classifier.joblib")
    joblib.dump(reg_lasso, MODELS_DOCS_DIR / "severity_lasso.joblib")
    print("✅ Models saved in:", MODELS_DOCS_DIR)


# 🚀 Bloc d’exécution
if __name__ == "__main__":
    main()

