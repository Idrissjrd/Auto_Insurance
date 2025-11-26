"""
Streamlit Page: Policy Lapse (Churn) Predictor
This file contains the function `churn_predictor` which
is imported by main_dashboard.py to display the interactive
churn prediction interface.
"""

from __future__ import annotations
from pathlib import Path
import joblib  # type: ignore
import pandas as pd

import streamlit as st
import json

HERE = Path(__file__).resolve()
ROOT_DIR = HERE.parents[3]
MODELS_DOCS_DIR = ROOT_DIR / "src" / "trustagence" / "models_docs"

# Loading churn model files
MODEL_STEM = "rf_churn_model"
PREPROCESSOR_STEM = "rf_churn_preprocessor"
FEATURES_STEM = "rf_churn_model_features"


@st.cache_resource
def load_churn_models():
    """
    Loads the churn model, preprocessor, and feature list.
    """
    model_path = MODELS_DOCS_DIR / f"{MODEL_STEM}.pkl"
    prep_path = MODELS_DOCS_DIR / f"{PREPROCESSOR_STEM}.joblib"
    features_path = MODELS_DOCS_DIR / f"{FEATURES_STEM}.json"

    model = None
    preprocessor = None
    features = []

    # Loading Preprocessor
    if prep_path.exists():
        try:
            preprocessor = joblib.load(prep_path)
        except Exception as e:
            st.error(f"❌ Churn Preprocessor could not be loaded: {e}")
    else:
        st.error(f"❌ Churn Preprocessor not found at {prep_path}")

    # Loading Model
    if model_path.exists():
        try:
            model = joblib.load(model_path)
        except Exception as e:
            st.error(f"❌ Churn Model could not be loaded: {e}")
    else:
        st.error(f"❌ Churn Model not found at {model_path}")

    # Loading features
    if features_path.exists():
        try:
            with open(features_path, "r") as f:
                features_dict = json.load(f)
                features = list(features_dict.values())

        except Exception as e:
            st.error(f"❌ Churn Features file could not be loaded: {e}")
    else:
        st.error(f"❌ Churn Features file not found at {features_path}")

    return preprocessor, model, features


def align_columns(df, expected_features):
    """
    Ensures the processed DataFrame (X_df) has the exact same columns
    (in the same order) as the model was trained on.
    """
    X_final = pd.DataFrame(columns=expected_features, index=df.index).fillna(0.0)

    for col in X_final.columns:
        if col in df.columns:
            X_final[col] = df[col].values
    return X_final


def churn_predictor() -> None:
    """
    This is the main function called by main_dashboard.py
    It displays the full churn predictor page.
    """
    preprocessor, model, expected_features = load_churn_models()

    st.markdown(
        "Estimate the **probability that a client will terminate their contract (churn)** "
        "based on their profile and policy details."
    )

    if not all([preprocessor, model, expected_features]):
        st.warning(
            "⚠️ One or more churn model artifacts are missing."
            "Please run `PYTHONPATH=src .venv/bin/python -m trustagence.model_work.train_churn_model`"
        )
        return

    # Prediction Form
    with st.form("prediction_form_churn"):
        st.subheader("Vehicle")
        col1, col2 = st.columns(2)
        with col1:
            value_vehicle = st.number_input(
                "Vehicle Value (€)", 500, 100000, 20000, key="churn_val"
            )
            vehicle_age = st.slider(
                "Vehicle Age (years)", 0, 40, 5, key="churn_veh_age"
            )
            type_risk = st.selectbox(
                "Vehicle Type",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Motorcycle",
                    2: "Van",
                    3: "Car",
                    4: "Agricultural",
                }[x],
                key="churn_risk",
            )
        with col2:
            power = st.number_input("Power (hp)", 40, 500, 110, key="churn_power")
            type_fuel = st.selectbox(
                "Fuel Type",
                [1, 2, 0],
                format_func=lambda x: {1: "Gasoline", 2: "Diesel", 0: "Other"}[x],
                key="churn_fuel",
            )
            n_doors = st.selectbox(
                "Number of Doors", [0, 2, 3, 4, 5, 6], key="churn_doors"
            )

        st.subheader("Driver / Contract")
        col3, col4 = st.columns(2)
        with col3:
            driver_age = st.slider("Driver Age", 18, 90, 35, key="churn_drv_age")
            driving_experience = st.slider(
                "Years of Experience", 0, 72, 15, key="churn_exp"
            )
            area = st.radio(
                "Area",
                [0, 1],
                format_func=lambda x: {0: "Rural", 1: "Urban"}[x],
                key="churn_area",
            )
        with col4:
            seniority = st.slider("Seniority (years)", 0, 50, 3, key="churn_seniority")

            n_claims_history = st.number_input(
                "Number of Past Claims (History)", 0, 20, 0, key="churn_claims"
            )
            r_claims_history = st.number_input(
                "Rate of Past Claims (History)", 0.0, 5.0, 0.0, 0.1, key="churn_rate"
            )

        second_driver = st.radio(
            "Second driver?",
            [0, 1],
            format_func=lambda x: {0: "No", 1: "Yes"}[x],
            key="churn_sec_drv",
        )

        submit = st.form_submit_button("Estimate Churn Probability")

    if not submit:
        return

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

    # Preprocessing
    try:
        X_processed = preprocessor.transform(input_data)

        num_features = preprocessor.named_transformers_["num"].feature_names_in_
        cat_features = preprocessor.named_transformers_["cat"][
            "onehot"
        ].get_feature_names_out()
        all_processed_features = list(num_features) + list(cat_features)

        X_df = pd.DataFrame(X_processed, columns=all_processed_features)

        X_final = align_columns(X_df, expected_features)

        # Predicting churn probability
        probability = model.predict_proba(X_final)[0, 1]
        prob_percent = probability * 100

        st.metric("Churn Probability", f"{prob_percent:,.1f} %")

        if prob_percent < 15:
            st.success("✅ **Low Risk.** This client is likely to stay.")
        elif prob_percent < 35:
            st.warning("⚠️ **Moderate Risk.** This client is at risk of churning.")
        else:
            st.error("🚨 **High Risk.** This client is very likely to churn.")

    except Exception as e:
        st.error(f"Error during prediction: {e}")
