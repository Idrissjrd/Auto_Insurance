"""
Streamlit Page: Expected Cost Predictor (for Insurer)
This script loads the full two-part (Frequency-Severity) model
to predict the expected annual cost for a client and calculates profitability.

It automatically fetches the Proposed Premium from the premium_predictor model,
and now includes a prediction for Policy Lapse Risk (Churn) and LTV.
"""

from __future__ import annotations
from pathlib import Path
import re
import joblib
import pandas as pd
import streamlit as st
import numpy as np
import statsmodels.api as sm

from trustagence.model_work.LTV_calculation import calculate_ltv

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
    """Safely extracts feature names from LightGBM / RF / sklearn models."""
    try:
        if hasattr(model, "feature_name_"):
            return model.feature_name_
        if hasattr(model, "booster_"):
            return model.booster_.feature_name()
        if hasattr(model, "feature_names_in_"):
            return list(model.feature_names_in_)
    except Exception:
        return None
    return None


@st.cache_resource
def load_cost_models():
    """Loads frequency, severity, premium and churn models."""
    if MODELS_DOCS_DIR is None:
        st.error("❌ `models_docs` folder not found.")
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

        # Frequency + preprocessor
        models["freq_model"] = joblib.load(freq_model_path)
        models["freq_preprocessor"] = joblib.load(freq_prep_path)
        models["freq_features"] = get_model_features(models["freq_model"])

        # Severity
        models["sev_model"] = joblib.load(sev_model_path)
        models["sev_features"] = get_model_features(models["sev_model"])

        # Premium
        if premium_model_path.exists():
            try:
                models["premium_model"] = sm.load_results(str(premium_model_path))
            except Exception as e:
                try:
                    models["premium_model"] = sm.load(str(premium_model_path))
                except Exception as load_e:
                    st.error(f"Failed to load Premium Model: {e} and {load_e}")
                    return models

            models["premium_preprocessor"] = joblib.load(premium_prep_path)
            models["premium_features"] = list(models["premium_model"].params.index)

        # Churn
        if churn_model_path.exists():
            models["churn_model"] = joblib.load(churn_model_path)
            models["churn_preprocessor"] = joblib.load(churn_prep_path)
            models["churn_features"] = get_model_features(models["churn_model"])

        return models

    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        return None


def clean_feature_names(columns):
    """Remove sklearn prefixes num__ / cat__ / remainder__."""
    return [re.sub(r"^.*?__", "", col) for col in columns]


def align_columns(df, expected_features):
    """Ensure DF has same columns as model training."""
    if expected_features is None:
        return df

    X_final = pd.DataFrame(columns=expected_features, index=df.index).fillna(0.0)

    for col in expected_features:
        if col in df.columns:
            X_final[col] = df[col].values

    return X_final


# Premium predictor


def get_predicted_premium(input_data, models) -> float:
    """Predict premium using GLM."""
    if "premium_model" not in models:
        return 350.0

    try:
        preprocessor = models["premium_preprocessor"]
        model = models["premium_model"]
        expected_features = models["premium_features"]

        processed = preprocessor.transform(input_data)

        num_f = preprocessor.named_transformers_["num"].feature_names_in_
        cat_f = preprocessor.named_transformers_["cat"][
            "onehot"
        ].get_feature_names_out()

        df_transformed = pd.DataFrame(processed, columns=list(num_f) + list(cat_f))

        df_const = sm.add_constant(df_transformed, prepend=True, has_constant="add")

        aligned = pd.DataFrame(columns=expected_features, index=[0]).fillna(0.0)
        for col in expected_features:
            if col in df_const.columns:
                aligned[col] = df_const[col].values
            elif col == "const":
                aligned[col] = 1.0

        return float(model.predict(aligned)[0])

    except Exception as e:
        st.error(f"Premium prediction error: {e}")
        return 0.0


# Streamlit page


def cost_predictor() -> None:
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

    st.markdown("### 🔍 Expected Annual Cost & Profitability Analysis")

    models = load_cost_models()
    if not models:
        st.warning("⚠️ Models missing.")
        return

    # Input form

    with st.form("prediction_form_cost"):
        st.subheader("Vehicle Information")
        col1, col2 = st.columns(2)

        with col1:
            value_vehicle = st.number_input("Vehicle Value (€)", 500, 100000, 20000)
            vehicle_age = st.slider("Vehicle Age", 0, 40, 5)

            type_risk = st.selectbox(
                "Vehicle Type",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Motorcycle",
                    2: "Van",
                    3: "Car",
                    4: "Agricultural",
                }.get(x, str(x)),
            )

        with col2:
            power = st.number_input("Power (HP)", 40, 500, 110)

            type_fuel = st.selectbox(
                "Fuel Type",
                [1, 2, 0],
                format_func=lambda x: {1: "Gasoline", 2: "Diesel", 0: "Other"}.get(
                    x, str(x)
                ),
            )
            n_doors = st.selectbox("Number of Doors", [0, 2, 3, 4, 5, 6])

        st.subheader("Driver & Contract")
        col3, col4 = st.columns(2)

        with col3:
            driver_age = st.slider("Driver Age", 18, 90, 35)
            driving_experience = st.slider("Driving Experience", 0, 72, 15)

            area = st.radio(
                "Area",
                [0, 1],
                format_func=lambda x: {0: "Rural", 1: "Urban"}.get(x, str(x)),
            )

            lapse = st.radio(
                "Previous Contract Lapse?",
                [0, 1],
                format_func=lambda x: {0: "No", 1: "Yes"}.get(x, str(x)),
            )

        with col4:
            seniority = st.slider("Seniority (years)", 0, 50, 3)
            second_driver = st.radio(
                "Second Driver?",
                [0, 1],
                format_func=lambda x: {0: "No", 1: "Yes"}.get(x, str(x)),
            )
            n_claims_history = st.number_input("Past Claims", 0, 10, 0)

        submitted = st.form_submit_button("Run Analysis")

    if not submitted:
        return

    r_claims_history = (
        n_claims_history / driving_experience if driving_experience > 0 else 0
    )

    # Input DF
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
        # Frequency
        freq_proc = models["freq_preprocessor"].transform(input_data)
        raw_cols = models["freq_preprocessor"].get_feature_names_out()
        df_freq = pd.DataFrame(freq_proc, columns=clean_feature_names(raw_cols))
        freq_final = align_columns(df_freq, models["freq_features"])
        probability_of_claim = models["freq_model"].predict_proba(freq_final)[0, 1]

        # Severity
        sev_final = align_columns(df_freq, models["sev_features"])
        log_sev = models["sev_model"].predict(sev_final)
        predicted_severity = float(np.expm1(log_sev[0]))

        expected_cost = probability_of_claim * predicted_severity

        # Churn
        if "churn_model" in models:
            churn_proc = models["churn_preprocessor"].transform(input_data)
            churn_raw = models["churn_preprocessor"].get_feature_names_out()
            churn_df = pd.DataFrame(churn_proc, columns=clean_feature_names(churn_raw))

            churn_final = align_columns(churn_df, models["churn_features"])
            churn_probability = models["churn_model"].predict_proba(churn_final)[0, 1]
        else:
            churn_probability = None

        # Premium
        proposed_premium = get_predicted_premium(input_data, models)

        # Profit
        pure_profit = proposed_premium - expected_cost

        # LTV
        if churn_probability is not None:
            try:
                ltv_value = calculate_ltv(
                    expected_profit=pure_profit,
                    churn_probability=churn_probability,
                )
            except Exception as e:
                st.error(f"LTV calculation error: {e}")
                ltv_value = None
        else:
            ltv_value = None

        # Display of results
        st.markdown("---")
        st.subheader("📊 Analysis Results")

        # 1. Expandeur : Risk Model (Sans barre de progression)
        with st.expander("seen Actuarial Risk Metrics (Cost Model)", expanded=False):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Claim Probability", f"{probability_of_claim:.1%}")
            with c2:
                st.metric("Predicted Severity", f"€{predicted_severity:,.2f}")
            with c3:
                st.metric("Expected Annual Cost", f"€{expected_cost:,.2f}")

        # 2. Expandeur : Churn Model (Sans barre de progression)
        with st.expander("seen Retention Analysis (Churn Model)", expanded=False):
            c_churn, empty = st.columns([1, 2])
            with c_churn:
                churn_disp = (
                    f"{churn_probability:.1%}"
                    if churn_probability is not None
                    else "N/A"
                )
                st.metric("Churn Probability", churn_disp)

        # 3. Expandeur : Financial Model
        with st.expander("seen Profitability & Financials", expanded=False):
            p1, p2, p3 = st.columns(3)
            with p1:
                st.metric("Predicted Premium", f"€{proposed_premium:,.2f}")
            with p2:
                st.metric("Expected Annual Profit", f"€{pure_profit:,.2f}")
            with p3:
                ltv_disp = "€{:.2f}".format(ltv_value) if ltv_value else "N/A"
                st.metric("Lifetime Value (LTV)", ltv_disp)

        # 4. Expandeur : Verdict Final (Caché par défaut)
        with st.expander("seen Final Decision", expanded=False):
            if pure_profit > 0:
                # Design pour PROFIT (Vert moderne)
                st.markdown(
                    f"""
                    <div style="
                        background-color: #ecfdf5;
                        border: 1px solid #10b981;
                        padding: 20px;
                        border-radius: 10px;
                        text-align: center;
                        margin-bottom: 10px;
                    ">
                        <h3 style="color: #064e3b; margin: 0; padding-bottom: 10px; font-family: sans-serif;">✅ Deal is Profitable</h3>
                        <p style="color: #047857; font-size: 1.1rem; margin: 0;">
                            Estimated Pure Profit<br>
                            <span style="font-size: 2.2rem; font-weight: 800; color: #059669;">€{pure_profit:,.2f}</span>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                # Design pour PERTE (Rouge moderne)
                st.markdown(
                    f"""
                    <div style="
                        background-color: #fef2f2;
                        border: 1px solid #ef4444;
                        padding: 20px;
                        border-radius: 10px;
                        text-align: center;
                        margin-bottom: 10px;
                    ">
                        <h3 style="color: #7f1d1d; margin: 0; padding-bottom: 10px; font-family: sans-serif;">⚠️ Deal is NOT Profitable</h3>
                        <p style="color: #b91c1c; font-size: 1.1rem; margin: 0;">
                            Projected Loss<br>
                            <span style="font-size: 2.2rem; font-weight: 800; color: #dc2626;">-€{-pure_profit:,.2f}</span>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    except Exception as e:
        st.error(f"Error during prediction: {e}")
