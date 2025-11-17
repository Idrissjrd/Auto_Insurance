"""
Streamlit Page: Expected Cost Predictor (for Insurer)
This script loads the full two-part (Frequency-Severity) model
to predict the expected annual cost for a client.
"""

from __future__ import annotations
from pathlib import Path

import joblib  # type: ignore
import pandas as pd
# import statsmodels.api as sm  <- This is not used here
import streamlit as st
import numpy as np
import json


HERE = Path(__file__).resolve()
ROOT_DIR = HERE.parents[3] 
MODELS_DOCS_DIR = ROOT_DIR / "src" / "trustagence" / "models_docs"

# Artifact Stems for the Two-Part Model 
FREQ_MODEL_STEM = "claim_classifier_lightgbm"
FREQ_PREPROCESSOR_STEM = "preprocessor_lightgbm" 
FREQ_FEATURES_STEM = "cost_frequency_features"

SEV_MODEL_STEM = "severity_regressor_lightgbm"
SEV_PREPROCESSOR_STEM = "preprocessor_lightgbm" 
SEV_FEATURES_STEM = "cost_severity_features"


@st.cache_resource
def load_cost_models():
    """
    Loads all components for the two-part cost model:
    1. Frequency Model (Classifier)
    2. Severity Model (Regressor)
    3. The Preprocessor (shared)
    """
    freq_model_path = MODELS_DOCS_DIR / f"{FREQ_MODEL_STEM}.joblib"
    freq_prep_path = MODELS_DOCS_DIR / f"{FREQ_PREPROCESSOR_STEM}.joblib"
    freq_features_path = MODELS_DOCS_DIR / f"{FREQ_FEATURES_STEM}.json"
    
    sev_model_path = MODELS_DOCS_DIR / f"{SEV_MODEL_STEM}.joblib"
    sev_features_path = MODELS_DOCS_DIR / f"{SEV_FEATURES_STEM}.json"

    models = {}
    
    try:
        # Load Frequency Model
        models["freq_model"] = joblib.load(freq_model_path)
        models["freq_preprocessor"] = joblib.load(freq_prep_path)
        # --- THIS IS THE FIX ---
        with open(freq_features_path, 'r') as f:
            features_dict = json.load(f)
            models["freq_features"] = list(features_dict.values())
            
        # Load Severity Model
        models["sev_model"] = joblib.load(sev_model_path)
        with open(sev_features_path, 'r') as f:
            features_dict_sev = json.load(f)
            models["sev_features"] = list(features_dict_sev.values())
        # --- END OF FIX ---

        return models

    except FileNotFoundError as e:
        st.error(f"❌ Critical Error: Cost model file not found. Ensure training scripts have run. Missing: {e.filename}")
        return None
    except Exception as e:
        st.error(f"❌ Error loading cost models: {e}")
        return None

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

def cost_predictor() -> None:
    """
    Streamlit page for predicting the *Expected Cost* of a claim.
    """
    models = load_cost_models()

    st.markdown(
        "Estimate the **Expected Annual Cost** for a client. This is the insurer's "
        "primary risk metric, calculated using a two-part (Frequency-Severity) model."
    )

    if not models:
        st.warning(
            "⚠️ One or more model artifacts are missing."
            "Please run `PYTHONPATH=src .venv/bin/python -m trustagence.model_work.model_cost_claims_year`"
        )
        return

    # Prediction Form for Cost Estimation
    with st.form("prediction_form_cost"):
        st.subheader("Vehicle")
        col1, col2 = st.columns(2)
        with col1:
            value_vehicle = st.number_input("Vehicle Value (€)", 500, 100000, 20000, key="cost_val")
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
                key="cost_risk"
            )
        with col2:
            power = st.number_input("Power (hp)", 40, 500, 110, key="cost_power")
            type_fuel = st.selectbox(
                "Fuel Type",
                [1, 2, 0],
                format_func=lambda x: {1: "Gasoline", 2: "Diesel", 0: "Other"}[x],
                key="cost_fuel"
            )
            n_doors = st.selectbox("Number of Doors", [0, 2, 3, 4, 5, 6], key="cost_doors")

        st.subheader("Driver / Contract")
        col3, col4 = st.columns(2)
        with col3:
            driver_age = st.slider("Driver Age", 18, 90, 35, key="cost_drv_age")
            driving_experience = st.slider("Years of Experience", 0, 72, 15, key="cost_exp")
            area = st.radio(
                "Area", [0, 1], format_func=lambda x: {0: "Rural", 1: "Urban"}[x], key="cost_area"
            )
        with col4:
            seniority = st.slider("Seniority (years)", 0, 50, 3, key="cost_seniority")
            second_driver = st.radio(
                "Second driver?", [0, 1], format_func=lambda x: {0: "No", 1: "Yes"}[x], key="cost_sec_drv"
            )

        submit = st.form_submit_button("Estimate Expected Cost")

    if not submit:
        return

    # Input DataFrame
    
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
            # The cost models were trained *without* claims history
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
        # Get Frequency (Probability) 
        freq_model = models["freq_model"]
        freq_prep = models["freq_preprocessor"]
        freq_features = models["freq_features"] # This is now a correct list of names

        freq_processed = freq_prep.transform(input_data)
        
        num_f = freq_prep.named_transformers_["num"].feature_names_in_
        cat_f = freq_prep.named_transformers_["cat"]["onehot"].get_feature_names_out()
        freq_df = pd.DataFrame(freq_processed, columns=(list(num_f) + list(cat_f)))
        
        freq_final = align_columns(freq_df, freq_features)
        probability_of_claim = freq_model.predict_proba(freq_final)[0, 1] 

        # Get Severity (Cost if claim) 
        sev_model = models["sev_model"]
        sev_prep = models["freq_preprocessor"] # Use the same preprocessor
        sev_features = models["sev_features"] # This is now a correct list of names

        sev_processed = sev_prep.transform(input_data)

        num_f_s = sev_prep.named_transformers_["num"].feature_names_in_
        cat_f_s = sev_prep.named_transformers_["cat"]["onehot"].get_feature_names_out()
        sev_df = pd.DataFrame(sev_processed, columns=(list(num_f_s) + list(cat_f_s)))
        
        sev_final = align_columns(sev_df, sev_features)
        
        pred_log_severity = sev_model.predict(sev_final)
        predicted_severity = np.expm1(pred_log_severity[0])

        # Final Calculation 
        expected_cost = probability_of_claim * predicted_severity
        
        # Display Results 
        st.subheader("Expected Cost Forecast (Insurer's View)")
        col1, col2, col3 = st.columns(3)
        col1.metric("Claim Probability (Frequency)", f"{probability_of_claim * 100:,.1f} %")
        col2.metric("Predicted Cost (Severity)", f"€{predicted_severity:,.2f}")
        col3.metric("Expected Annual Cost (Risk)", f"€{expected_cost:,.2f}")
        
        st.info(
            "The **Expected Annual Cost** is the *Probability* of a claim multiplied by the "
            "*Severity* (predicted cost) of that claim. This is the 'true' risk cost."
        )

    except Exception as e:
        st.error(f"Error during prediction: {e}")