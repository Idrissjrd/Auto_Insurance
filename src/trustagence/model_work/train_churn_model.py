"""
Churn Prediction Model (Logistic Regression)
This script trains a model to predict the probability
of a customer lapsing (churning).
"""
import pandas as pd
import numpy as np
import sys
import joblib
from pathlib import Path

# --- Import scikit-learn ---
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
    import matplotlib.pyplot as plt
except ImportError:
    print("Error: Could not import sklearn. Please ensure scikit-learn is installed.")
    sys.exit(1)


# --- All imports are relative to the 'src' folder ---
try:
    from trustagence.engineering.load_data import load_data
    from trustagence.model_work.preprocessing import preprocess_data_for_modeling
    
except ImportError as e:
    print(f"Error: Could not import necessary modules. Make sure all __init__.py files are present.")
    print(f"Details: {e}")
    sys.exit(1)


# --- Set correct output directory ---
MODELS_DOCS_DIR = Path.cwd() / "src" / "trustagence" / "models_docs"


def plot_roc_curve(y_test, y_pred_proba, auc_score):
    """Plots and saves the ROC curve."""
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', label=f'Logistic Regression (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='red', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Churn Model')
    plt.legend()
    
    MODELS_DOCS_DIR.mkdir(exist_ok=True)
    output_path = MODELS_DOCS_DIR / "churn_model_roc_curve.png"
    plt.savefig(output_path)
    print(f"✅ ROC curve saved to {output_path}")
    plt.close()

def train_churn_model(X_train, y_train):
    """
    Trains a Logistic Regression model for churn.
    """
    print("\n--- Starting Logistic Regression Model Fitting ---")
    
    # Increased max_iter from 1000 to 5000 to ensure convergence
    model = LogisticRegression(random_state=42, class_weight='balanced', max_iter=5000, n_jobs=-1)
    
    try:
        model.fit(X_train, y_train)
    except Exception as e:
        print(f"Error during model fitting: {e}")
        return None

    print(f"✅ Model fitting complete.")
    return model


def main():
    """
    Main function to run the data loading, preprocessing,
    and churn modeling process.
    """
    print("--- Starting Churn Modeling Process (Logistic Regression) ---")
    
    # 1. Load base data from the web
    print("Step 1: Loading base data...")
    base_df = load_data()
        
    if base_df is None or base_df.empty:
        print("❌ Failed to load base data. Exiting.")
        return

    # --- THIS IS THE NEW DIAGNOSTIC LINE ---
    print(f"\nDEBUG: Unique values in 'lapse' column: {base_df['lapse'].unique()}\n")
    # --- END OF DIAGNOSTIC LINE ---

    # 2. Apply shared preprocessing
    print("Step 2: Applying shared preprocessing...")
    X_train, X_test, y_train, y_test, preprocessor, all_features = \
        preprocess_data_for_modeling(base_df, target_column='lapse')
    
    if X_train is None or X_train.empty or y_train.empty:
        print("❌ Preprocessing failed or resulted in empty data. Exiting.")
        return
        
    # 3. Train the churn model (using only training data)
    print("Step 3: Running Logistic Regression...")
    model = train_churn_model(X_train, y_train)
    
    if model:
        # 4. Calculate Prediction Error on the Test Data
        print("\n--- Model Evaluation (on Test Data) ---")
        
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        print(f"\nModel AUC Score: {auc_score:,.4f}")
        print("\nClassification Report (Test Data):")
        print(classification_report(y_test, y_pred))
        
        print("\nConfusion Matrix (Test Data):")
        print("         (Predicted 0) (Predicted 1)")
        print(confusion_matrix(y_test, y_pred))

        # Plot ROC curve
        plot_roc_curve(y_test, y_pred_proba, auc_score)

        # 5. Show Feature Importance
        print("\n--- Top 15 Features Influencing Churn ---")
        coefficients = model.coef_[0]
        coef_df = pd.DataFrame({
            'Feature': all_features,
            'Coefficient': coefficients,
            'Abs_Coefficient': np.abs(coefficients)
        }).sort_values(by='Abs_Coefficient', ascending=False)
        
        print(coef_df[['Feature', 'Coefficient']].head(15))

        # 6. Save the final model and preprocessor
        print("\n--- Saving final model and preprocessor ---")
        
        MODELS_DOCS_DIR.mkdir(exist_ok=True)
        
        model_path = MODELS_DOCS_DIR / "churn_model.pkl"
        preprocessor_path = MODELS_DOCS_DIR / "churn_preprocessor.joblib"
        features_path = MODELS_DOCS_DIR / "churn_model_features.json"

        joblib.dump(model, model_path)
        print(f"✅ Churn model saved to {model_path}")
        
        joblib.dump(preprocessor, preprocessor_path)
        print(f"✅ Churn preprocessor saved to {preprocessor_path}")

        pd.Series(all_features).to_json(features_path, indent=2)
        print(f"✅ Churn feature list saved to {features_path}")

    else:
        print("❌ Churn model training failed.")

if __name__ == "__main__":
    main()