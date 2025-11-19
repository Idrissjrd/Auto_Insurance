"""
Streamlit Page: Expected Cost Predictor (for Insurer)
This script loads the full two-part (Frequency-Severity) model
to predict the expected annual cost for a client.
"""

from __future__ import annotations
from pathlib import Path
import re

import joblib
import pandas as pd
import streamlit as st
import numpy as np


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


def get_model_features(model):
    """
    Safely extracts feature names from a LightGBM model (sklearn API or Booster).
    """
    try:
        if hasattr(model, "feature_name_"):
            return model.feature_name_

        if hasattr(model, "booster_"):
            return model.booster_.feature_name()

        if hasattr(model, "feature_name"):
            return model.feature_name()
    except Exception:
        pass
    return None


@st.cache_resource
def load_cost_models():
    """
    Loads all components for the two-part cost model.
    """
    if MODELS_DOCS_DIR is None:
        st.error("❌ **Critical Error: `models_docs` folder not found.**")
        return None

    freq_model_path = MODELS_DOCS_DIR / f"{FREQ_MODEL_STEM}.joblib"
    freq_prep_path = MODELS_DOCS_DIR / f"{FREQ_PREPROCESSOR_STEM}.joblib"

    sev_model_path = MODELS_DOCS_DIR / f"{SEV_MODEL_STEM}.joblib"

    models = {}

    try:
        if not freq_model_path.exists():
            raise FileNotFoundError(f"Frequency model not found at: {freq_model_path}")

        models["freq_model"] = joblib.load(freq_model_path)
        models["freq_preprocessor"] = joblib.load(freq_prep_path)

        models["freq_features"] = get_model_features(models["freq_model"])

        # Severuty components
        if not sev_model_path.exists():
            raise FileNotFoundError(f"Severity model not found at: {sev_model_path}")

        models["sev_model"] = joblib.load(sev_model_path)
        models["sev_features"] = get_model_features(models["sev_model"])

        return models

    except Exception as e:
        st.error(f"❌ **Error loading cost models:** {e}")
        return None


def clean_feature_names(columns):
    """
    Removes sklearn prefixes like 'num__', 'cat__', 'remainder__'
    to match the original feature names expected by LightGBM.
    """
    return [re.sub(r"^.*?__", "", col) for col in columns]


def align_columns(df, expected_features):
    """
    Smart alignment: Tries to match columns even if order differs.
    """
    if expected_features is None:
        return df

    X_final = pd.DataFrame(columns=expected_features, index=df.index).fillna(0.0)

    # Are there exact matches?
    for col in X_final.columns:
        if col in df.columns:
            X_final[col] = df[col].values

    return X_final


def cost_predictor() -> None:
    """
    Streamlit page for predicting the *Expected Cost* of a claim.
    """

    # Forcing black text to actually see smth
    st.markdown(
        """
        <style>
        /* Force the metric value (the big number) to be black */
        div[data-testid="stMetricValue"] {
            color: #000000 !important;
        }
        /* Force the metric label to be dark grey */
        div[data-testid="stMetricLabel"] {
            color: #333333 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    models = load_cost_models()

    st.markdown("Estimate the **Expected Annual Cost** for a client.")

    if not models:
        st.warning("⚠️ Models could not be loaded.")
        return

    # Prediction Form
    with st.form("prediction_form_cost"):
        st.subheader("Vehicle")
        col1, col2 = st.columns(2)
        with col1:
            value_vehicle = st.number_input(
                "Vehicle Value (€)", 500, 100000, 20000, key="cost_val"
            )
            vehicle_age = st.slider("Vehicle Age (years)", 0, 40, 5, key="cost_veh_age")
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
            power = st.number_input("Power (hp)", 40, 500, 110, key="cost_power")
            type_fuel = st.selectbox(
                "Fuel Type",
                [1, 2, 0],
                format_func=lambda x: {1: "Gasoline", 2: "Diesel", 0: "Other"}[x],
            )
            n_doors = st.selectbox(
                "Number of Doors", [0, 2, 3, 4, 5, 6], key="cost_doors"
            )

        st.subheader("Driver")
        col3, col4 = st.columns(2)
        with col3:
            driver_age = st.slider("Driver Age", 18, 90, 35, key="cost_drv_age")
            driving_experience = st.slider(
                "Years of Experience", 0, 72, 15, key="cost_exp"
            )
            area = st.radio(
                "Area", [0, 1], format_func=lambda x: {0: "Rural", 1: "Urban"}[x]
            )
        with col4:
            seniority = st.slider("Seniority (years)", 0, 50, 3, key="cost_seniority")
            second_driver = st.radio(
                "Second driver?", [0, 1], format_func=lambda x: {0: "No", 1: "Yes"}[x]
            )

        submit = st.form_submit_button("Estimate Expected Cost")

    if not submit:
        return

    # Inputing DataFrame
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
            "lapse": [0],
            "second_driver": [second_driver],
            "n_claims_history": [0],
            "r_claims_history": [0],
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
        # 1. Loading Components
        freq_model = models["freq_model"]
        freq_prep = models["freq_preprocessor"]
        freq_features = models["freq_features"]

        sev_model = models["sev_model"]
        sev_features = models["sev_features"]

        # 2. Transforming Data
        processed_data = freq_prep.transform(input_data)

        # 3. Getting Column Names & Clean Them
        try:
            raw_cols = freq_prep.get_feature_names_out()
        except AttributeError:
            num_f = freq_prep.named_transformers_["num"].feature_names_in_
            cat_f = freq_prep.named_transformers_["cat"][
                "onehot"
            ].get_feature_names_out()
            raw_cols = list(num_f) + list(cat_f)

        cleaned_cols = clean_feature_names(raw_cols)

        # 4. Creating DataFrame with clean names
        df_processed = pd.DataFrame(processed_data, columns=cleaned_cols)

        # 5. Aligning & Predicting (Frequency)
        freq_final = align_columns(df_processed, freq_features)
        probability_of_claim = freq_model.predict_proba(freq_final)[0, 1]

        # 6. Aligning & Predicting Severity
        sev_final = align_columns(df_processed, sev_features)
        pred_log_severity = sev_model.predict(sev_final)
        predicted_severity = np.expm1(pred_log_severity[0])

        # 7. Result
        expected_cost = probability_of_claim * predicted_severity

        st.subheader("Expected Cost Forecast")
        col1, col2, col3 = st.columns(3)
        col1.metric("Claim Probability", f"{probability_of_claim * 100:,.1f} %")
        col2.metric("Predicted Severity", f"€{predicted_severity:,.2f}")
        col3.metric("Expected Annual Cost", f"€{expected_cost:,.2f}")

    except Exception as e:
        st.error(f"Error during prediction: {e}")
