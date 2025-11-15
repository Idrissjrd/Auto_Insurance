from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error

# Classification
clf = LGBMClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_estimators=200)
clf.fit(X_train, y_train_flag)
y_prob_test = clf.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test_flag, y_prob_test)
print(f"Classifier AUC: {auc:.4f}")

# Régression (sévérité)
train_pos_mask = y_train_amt > 0
X_reg_train = X_train.loc[train_pos_mask]
y_reg_train = np.log1p(y_train_amt[train_pos_mask])

reg = LGBMRegressor(random_state=RANDOM_STATE, n_estimators=300)
reg.fit(X_reg_train, y_reg_train)

y_amount_pred_all = np.expm1(reg.predict(X_test))
expected_cost = y_prob_test * y_amount_pred_all

rmse_expected = np.sqrt(mean_squared_error(y_test_amt, expected_cost))
mae_expected = mean_absolute_error(y_test_amt, expected_cost)

print(f"Expected-cost RMSE: {rmse_expected:.2f}")
print(f"Expected-cost MAE: {mae_expected:.2f}")


