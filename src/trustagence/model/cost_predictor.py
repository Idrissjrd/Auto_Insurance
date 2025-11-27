"""
Streamlit Page: Expected Cost Predictor (for Insurer)
This script loads the full two-part (Frequency-Severity) model
to predict the expected annual cost for a client and calculates profitability.

It automatically fetches the Proposed Premium from the premium_predictor model,
and now includes a prediction for Policy Lapse Risk (Churn).
"""

from __future__ import annotations
from pathlib import Path
import re

import joblib
import pandas as pd
import streamlit as st
import numpy as np
import statsmodels.api as sm

HERE = Path(__file__).resolve()
ROOT_DIR = HERE.parents[3]

POSSIBLE_PATHS = [
    ROOT_DIR / "src" / "trustagence" / "model_work" / "models_docs",
    ROOT_DIR / "src" / "trustagence" / "model" / "models_docs",
    ROOT_DIR / "src" / "trustagence" / "models_docs",
]
MODELS_DOCS_DIR = next((p for p in POSSIBLE_PATHS if p.exists()), None)

FREQ_MODEL_STEM = "claim_classifier_lightgbm"
FREQ_PREPROCESSOR_STEM = "preprocessor_lightgbm"
SEV_MODEL_STEM = "severity_regressor_lightgbm"
SEV_PREPROCESSOR_STEM = "preprocessor_lightgbm"

PREMIUM_MODEL_STEM = "premium_model"
PREMIUM_PREPROCESSOR_STEM = "premium_preprocessor"
PREMIUM_MODEL_EXT = ".pkl"

CHURN_MODEL_STEM = "rf_churn_model"
CHURN_PREPROCESSOR_STEM = "rf_churn_preprocessor"
CHURN_MODEL_EXT = ".pkl"


def get_model_features(model):
    """Safely extracts feature names from a LightGBM/Random Forest model."""
    try:
        if hasattr(model, "feature_name_"):
            return model.feature_name_
        if hasattr(model, "booster_"):
            return model.booster_.feature_name()
        if hasattr(model, "feature_names_in_"):
            return list(model.feature_names_in_)
        if hasattr(model, "feature_name"):
            return model.feature_name()
    except Exception:
        return None
    return None


@st.cache_resource
def load_cost_models():
    """Loads all components for the cost, premium, and churn models."""
    if MODELS_DOCS_DIR is None:
        st.error("❌ **Critical Error: `models_docs` folder not found.**")
        return None

    freq_model_path = MODELS_DOCS_DIR / f"{FREQ_MODEL_STEM}.joblib"
    freq_prep_path = MODELS_DOCS_DIR / f"{FREQ_PREPROCESSOR_STEM}.joblib"
    sev_model_path = MODELS_DOCS_DIR / f"{SEV_MODEL_STEM}.joblib"
    premium_model_path = MODELS_DOCS_DIR / f"{PREMIUM_MODEL_STEM}{PREMIUM_MODEL_EXT}"
    premium_prep_path = MODELS_DOCS_DIR / f"{PREMIUM_PREPROCESSOR_STEM}.joblib"
    churn_model_path = MODELS_DOCS_DIR / f"{CHURN_MODEL_STEM}{CHURN_MODEL_EXT}"
    churn_prep_path = MODELS_DOCS_DIR / f"{CHURN_PREPROCESSOR_STEM}.joblib"

    models = {}

    try:
        if not freq_model_path.exists():
            raise FileNotFoundError(f"Frequency model not found at: {freq_model_path}")

        if not sev_model_path.exists():
            raise FileNotFoundError(f"Severity model not found at: {sev_model_path}")

        models["freq_model"] = joblib.load(freq_model_path)
        models["freq_preprocessor"] = joblib.load(freq_prep_path)
        models["freq_features"] = get_model_features(models["freq_model"])

        models["sev_model"] = joblib.load(sev_model_path)
        models["sev_features"] = get_model_features(models["sev_model"])

        if premium_model_path.exists():
            try:
                models["premium_model"] = sm.load_results(str(premium_model_path))
            except Exception:
                models["premium_model"] = sm.load(str(premium_model_path))

            models["premium_preprocessor"] = joblib.load(premium_prep_path)
            models["premium_features"] = list(models["premium_model"].params.index)
        else:
            st.warning(
                f"⚠️ Premium Model not found at: {premium_model_path}. "
                "Cannot calculate accurate predicted premium."
            )

        if churn_model_path.exists():
            models["churn_model"] = joblib.load(churn_model_path)
            models["churn_preprocessor"] = joblib.load(churn_prep_path)
            models["churn_features"] = get_model_features(models["churn_model"])
        else:
            st.warning(
                f"⚠️ Churn Model not found at: {churn_model_path}. "
                "Churn analysis disabled."
            )

        return models

    except Exception as e:
        st.error(f"❌ **Error loading models:** {e}")
        return None


def clean_feature_names(columns):
    """Removes sklearn prefixes like 'num__', 'cat__', 'remainder__'."""
    return [re.sub(r"^.*?__", "", col) for col in columns]


def align_columns(df, expected_features):
    """Ensures processed DataFrame has the exact same columns as training data."""
    if expected_features is None:
        return df

    X_final = pd.DataFrame(columns=expected_features, index=df.index).fillna(0.0)

    for col in expected_features:
        if col in df.columns:
            X_final[col] = df[col].values

    return X_final


def get_predicted_premium(input_data, models) -> float:
    """
    Predicts the premium price using the loaded GLM model logic.
    """
    if "premium_model" not in models:
        return 350.0

    try:
        preprocessor = models["premium_preprocessor"]
        model = models["premium_model"]
        expected_features = models["premium_features"]

        input_processed = preprocessor.transform(input_data)

        num_features = preprocessor.named_transformers_["num"].feature_names_in_
        cat_features = preprocessor.named_transformers_["cat"][
            "onehot"
        ].get_feature_names_out()
        all_features = list(num_features) + list(cat_features)

        input_df = pd.DataFrame(input_processed, columns=all_features)

        input_df_with_const = sm.add_constant(
            input_df, prepend=True, has_constant="add"
        )

        input_aligned = pd.DataFrame(columns=expected_features, index=[0]).fillna(0.0)

        for col in expected_features:
            if col in input_df_with_const.columns:
                input_aligned[col] = input_df_with_const[col].values
            elif col == "const":
                input_aligned[col] = 1.0

        prediction = model.predict(input_aligned)
        return float(prediction[0])

    except Exception as e:
        st.error(f"Error during Premium Prediction: {e}")
        return 0.0


def cost_predictor() -> None:
    """Streamlit page for predicting Expected Cost and profitability."""

    st.markdown(
        """
        <style>
        div[data-testid="stMetricValue"] { color: #000000 !important; }
        div[data-testid="stMetricLabel"] { color: #333333 !important; }
        .stAlert { margin-top: 15px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    models = load_cost_models()
    st.markdown("Estimate the **Expected Annual Cost** for a client.")

    if not models or "premium_model" not in models:
        st.warning("⚠️ Models could not be loaded or Premium Model is missing.")
        return

    # FORM
    with st.form("prediction_form_cost"):
        st.subheader("Vehicle")
        col1, col2 = st.columns(2)

        with col1:
            value_vehicle = st.number_input("Vehicle Value (€)", 500, 100000, 20000)
            vehicle_age = st.slider("Vehicle Age (years)", 0, 40, 5)
            type_risk = st.selectbox(
                "Vehicle Type",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Motorcycle",
                    2: "Van",
                    3: "Car",
                    4: "Agricultural",
                }[x],
            )

        with col2:
            power = st.number_input("Power (hp)", 40, 500, 110)
            type_fuel = st.selectbox(
                "Fuel Type",
                [1, 2, 0],
                format_func=lambda x: {
                    1: "Gasoline",
                    2: "Diesel",
                    0: "Other",
                }[x],
            )
            n_doors = st.selectbox("Number of Doors", [0, 2, 3, 4, 5, 6])

        st.subheader("Driver / Contract")
        col3, col4 = st.columns(2)

        with col3:
            driver_age = st.slider("Driver Age", 18, 90, 35)
            driving_experience = st.slider("Years of Experience", 0, 72, 15)
            area = st.radio(
                "Area",
                [0, 1],
                format_func=lambda x: {0: "Rural", 1: "Urban"}[x],
            )
            lapse = st.radio(
                "Contract previously cancelled?",
                [0, 1],
                format_func=lambda x: {"No": 0, "Yes": 1}.get("Yes" if x else "No"),
            )

        with col4:
            seniority = st.slider("Seniority (years)", 0, 50, 3)
            second_driver = st.radio(
                "Second driver?",
                [0, 1],
                format_func=lambda x: {0: "No", 1: "Yes"}[x],
            )
            n_claims_history = st.number_input(
                "Number of Past Claims (History)",
                min_value=0,
                max_value=10,
                value=0,
            )

        submit = st.form_submit_button("Run Full Analysis")

    if not submit:
        return

    r_claims_history = (
        n_claims_history / driving_experience if driving_experience > 0 else 0
    )

    # Build input DataFrame
    input_data = pd.DataFrame(
        {
            "value_vehicle": [value_vehicle],
            "vehicle_age": [vehicle_age],
            "type_risk": [type_risk],
            "power": [power],
            "type_fuel": [type_fuel],
            "n_doors": [n_doors],
            "driver_age": [driver_age],
            "driving_experience": [driving_experience],
            "area": [area],
            "seniority": [seniority],
            "lapse": [lapse],
            "second_driver": [second_driver],
            "n_claims_history": [n_claims_history],
            "r_claims_history": [r_claims_history],
            "policies_in_force": [1],
            "max_policies": [1],
            "max_products": [1],
            "cylinder_capacity": [1600],
            "length": [4.5],
            "weight": [1300],
            "distribution_channel": [0],
            "payment": [0],
        }
    )

    try:
        # FREQUENCY
        freq_prep = models["freq_preprocessor"]
        freq_processed = freq_prep.transform(input_data)

        try:
            raw_cols = freq_prep.get_feature_names_out()
        except AttributeError:
            num_f = freq_prep.named_transformers_["num"].feature_names_in_
            cat_f = freq_prep.named_transformers_["cat"][
                "onehot"
            ].get_feature_names_out()
            raw_cols = list(num_f) + list(cat_f)

        cleaned_cols = clean_feature_names(raw_cols)
        df_processed = pd.DataFrame(freq_processed, columns=cleaned_cols)

        freq_final = align_columns(df_processed, models["freq_features"])
        probability_of_claim = models["freq_model"].predict_proba(freq_final)[0, 1]

        # SEVERITY
        sev_final = align_columns(df_processed, models["sev_features"])
        log_sev = models["sev_model"].predict(sev_final)
        predicted_severity = float(np.expm1(log_sev[0]))

        expected_cost = probability_of_claim * predicted_severity

        # CHURN
        churn_probability = None
        if "churn_model" in models:
            churn_prep = models["churn_preprocessor"]
            churn_model = models["churn_model"]
            churn_features = models["churn_features"]

            churn_processed = churn_prep.transform(input_data)

            try:
                churn_raw_cols = churn_prep.get_feature_names_out()
            except AttributeError:
                churn_num_f = churn_prep.named_transformers_["num"].feature_names_in_
                churn_cat_f = churn_prep.named_transformers_["cat"][
                    "onehot"
                ].get_feature_names_out()
                churn_raw_cols = list(churn_num_f) + list(churn_cat_f)

            churn_cleaned = clean_feature_names(churn_raw_cols)
            churn_df = pd.DataFrame(churn_processed, columns=churn_cleaned)

            churn_final = align_columns(churn_df, churn_features)
            churn_probability = churn_model.predict_proba(churn_final)[0, 1]

        # PREMIUM
        proposed_premium = get_predicted_premium(input_data, models)

        # PROFITABILITY
        pure_profit = proposed_premium - expected_cost
        profit_margin_pct = (
            (pure_profit / proposed_premium) * 100 if proposed_premium > 0 else 0
        )

        # DISPLAY RESULTS
        st.subheader("Actuarial Risk Metrics")

        cols = st.columns(4)
        cols[0].metric("Claim Probability", f"{probability_of_claim * 100:,.1f} %")
        cols[1].metric("Predicted Severity", f"€{predicted_severity:,.2f}")
        cols[2].metric("Expected Annual Cost (Risk)", f"€{expected_cost:,.2f}")

        if churn_probability is not None:
            cols[3].metric("Lapse Risk (Churn)", f"{churn_probability * 100:,.1f} %")
            st.info(
                f"ℹ️ **Strategic Risk:** High Churn Probability "
                f"({churn_probability * 100:,.1f}%) may undermine long-term profit."
            )

        st.subheader("Profitability Analysis")

        pc1, pc2 = st.columns(2)
        pc1.metric("Predicted Premium (Revenue)", f"€{proposed_premium:,.2f}")
        pc2.metric("Estimated Expected Revenue", f"€{pure_profit:,.2f}")

        if pure_profit > 0:
            st.success(f"✅ **Deal is Profitable.** Margin: {profit_margin_pct:,.1f}%")
        else:
            st.error(
                f"❌ **Deal Not Profitable.** Expected Risk (€{expected_cost:,.2f}) "
                f"exceeds Premium (€{proposed_premium:,.2f})."
            )

    except Exception as e:
        st.error(f"Error during prediction: {e}")
