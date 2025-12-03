import streamlit as st
import pandas as pd
import os
import base64
from pathlib import Path

# base analysis tools
from trustagence.analysis.search_by_power import search_by_power
from trustagence.analysis.search_by_type_and_power import search_by_type_and_power
from trustagence.analysis.variable_analysis import variable_analysis
from trustagence.analysis.bivariate_analysis import bivariate_analysis
from trustagence.analysis.search_by_vehicle_type import search_by_vehicle_type
from trustagence.engineering.load_data import load_data

# Unified prediction model
from trustagence.model.cost_predictor import cost_predictor 


def get_base64_image(image_path_relative):
    project_root = Path(os.getcwd())
    absolute_logo_path = project_root / image_path_relative

    with open(absolute_logo_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()


def load_css(file_path_relative):
    project_root = Path(os.getcwd())
    absolute_css_path = project_root / file_path_relative

    try:
        with open(absolute_css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass


def configure_page():
    st.set_page_config(
        page_title="TrustAgence - Car Insurance Analysis",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_css("assets/style/style.css")

    hide_footer = """
    <style>
    footer {visibility: hidden;}
    </style>
    """
    st.markdown(hide_footer, unsafe_allow_html=True)


def display_sidebar():
    logo_path = "assets/logo/logo_trustagence.png"

    try:
        st.sidebar.image(logo_path, width=150)
    except FileNotFoundError:
        st.sidebar.error("Logo not found.")

    menu_selection = st.sidebar.selectbox(
        "Navigate Sections:",
        [
            "Home Page",
            "Analysis Hub",
        ],
    )

    if menu_selection == "Analysis Hub":
        analysis_choice = st.sidebar.selectbox(
            "Choose a Tool:",
            [
                "Select a Tool",
                "Analysis",
                "Basic Exploratory Analysis",
            ],
        )
        return analysis_choice

    return menu_selection


# --- PAGE D'ACCUEIL ---


def show_home_page() -> None:
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        """
        <h1 style='text-align: center; font-size: 4.2rem; font-weight: 700; color: #1C1C1E; font-family: -apple-system;'>
            Optimize Your Risk, Maximize Your Trust
        </h1>
        <p style='text-align: center; font-size: 1.2rem; color: #6C6C70; margin-bottom: 3rem;'>
            Welcome to TrustAgence. Our platform leverages <strong style='color:#1C1C1E;'>advanced analytical capabilities</strong> and <strong style='color:#1C1C1E;'>state-of-the-art predictive models</strong> to explore the complex car insurance dataset. We provide <strong style='color:#1C1C1E;'>actionable insights</strong> into critical risk factors and precise predictions for premiums, claim severities, and lapse risk. Our goal is to transform raw insurance data into strategic business intelligence, enabling better decision-making in pricing, underwriting, and risk management.
        </p>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 4, 1])

    with col2:
        st.markdown(
            """
            <div class='home-card' style='
                padding: 30px;
                border-radius: 18px;
                background-color: #FFFFFF;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05);
                text-align: left;
            '>
                <h3 style='font-weight: 600; color: #007AFF; margin-top: 0;'>Our Analysis Methodology: A Data Science Pipeline</h3>
                <p style="color: #495057; line-height: 1.6; text-align: justify;">
                The core of this application is built on a robust data science workflow, ensuring reliability and accuracy from data ingestion to final prediction:
                </p>
                <ul style="padding-left: 20px;">
                    <li><strong style="color: #333; font-weight: 700;">Exploratory Analysis (EDA):</strong> A deep investigation of distributions and correlations to uncover behavioral patterns affecting claim probability, pricing, and contract performance.</li>
                    <li><strong style="color: #333; font-weight: 700;">Feature Engineering:</strong> Transformation of raw inputs into optimized, model-ready features through encoding, scaling, and advanced variable construction.</li>
                    <li><strong style="color: #333; font-weight: 700;">Predictive Modeling:</strong> Premium pricing is powered by a <strong>Gamma GLM</strong>, claim severity by a <strong>Two-stage LightGBM</strong>, and lapse probability by a <strong>Random Forest</strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- PAGE HUB D'ANALYSE ---


def show_analysis_hub(df: pd.DataFrame) -> None:
    # Titre avec effet WOW (Classe CSS .gradient-text)
    st.markdown("<h1 style='text-align: center; font-size: 3rem;'><span class='gradient-text'>Analysis & Modeling Center</span></h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #6C6C70; margin-bottom: 40px;'>Central command for predictive intelligence and data exploration.</p>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # --- CARTE 1 : GLOBAL PREDICTION ENGINE ---
    with col1:
        st.markdown(
            """
            <div class='hub-card'>
                <div style="display: flex; align-items: center; margin-bottom: 15px;">
                    <span style="font-size: 2rem; margin-right: 15px;">🚀</span>
                    <h3 style="margin: 0; color: #007AFF;">Global Prediction Engine</h3>
                </div>
                <h4 style="margin-top: 0; color: #1C1C1E;">Unified Risk & Profitability Analysis</h4>
                <p style='text-align: justify; color: #495057; font-size: 0.95rem;'>
                    Launch the comprehensive analysis tool. This unified model simultaneously predicts <strong>Insurance Premium</strong>, <strong>Claim Severity</strong>, and <strong>Churn Risk</strong> to provide a complete financial overview (LTV & Profitability).
                </p>
                <div style="margin-top: 20px; font-weight: 600; color: #007AFF; font-size: 0.9rem;">
                    ➔ Ready to launch
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- CARTE 2 : EXPLORATORY TOOLS ---
    with col2:
        st.markdown(
            """
            <div class='hub-card' style='border-left: 5px solid #34C759 !important;'>
                <style>.hub-card:hover::before { background: #34C759 !important; }</style>
                <div style="display: flex; align-items: center; margin-bottom: 15px;">
                    <span style="font-size: 2rem; margin-right: 15px;">📊</span>
                    <h3 style="margin: 0; color: #34C759;">Exploratory Tools</h3>
                </div>
                <h4 style="margin-top: 0; color: #1C1C1E;">Basic Exploratory Analysis</h4>
                <p style='text-align: justify; color: #495057; font-size: 0.95rem;'>
                    Access detailed descriptive statistics, bivariate plots, and customized risk profiles. This foundation is key to understanding the underlying structure of the data using <strong>Univariate, Bivariate & Power Analyses</strong>.
                </p>
                <div style="margin-top: 20px; font-weight: 600; color: #34C759; font-size: 0.9rem;">
                    ➔ Explore Data
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- SECTION : UNDERLYING INTELLIGENCE (GRID) ---
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center; margin-bottom: 25px;'>🧠 Underlying Predictive Intelligence</h3>", unsafe_allow_html=True)
    
    # Grid Layout pour les 3 modèles
    m1, m2, m3 = st.columns(3)
    
    with m1:
        st.markdown(
            """
            <div class='model-step-card'>
                <div class='icon-box'>💰</div>
                <h4 style='color: #333; margin-bottom: 10px;'>1. Premium Pricing</h4>
                <p style='font-size: 0.85rem; color: #666;'>
                    Powered by a <strong>Gamma GLM</strong> (Generalized Linear Model) with log link and BIC-optimized features for actuarially fair pricing.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m2:
        st.markdown(
            """
            <div class='model-step-card'>
                <div class='icon-box'>💥</div>
                <h4 style='color: #333; margin-bottom: 10px;'>2. Claim Severity</h4>
                <p style='font-size: 0.85rem; color: #666;'>
                    Estimated using a <strong>Two-stage LightGBM</strong> approach (Frequency × Severity) to predict total expected cost with high precision.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m3:
        st.markdown(
            """
            <div class='model-step-card'>
                <div class='icon-box'>⏳</div>
                <h4 style='color: #333; margin-bottom: 10px;'>3. Churn Risk</h4>
                <p style='font-size: 0.85rem; color: #666;'>
                    Calculated via a <strong>Random Forest Classifier</strong> to assess the likelihood of policy lapse and inform retention strategies.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    # Appel du modèle unique
    cost_predictor()


# --- ROUTER PRINCIPAL ---


def run_dashboard() -> None:
    configure_page()

    menu_choice = display_sidebar()

    df = load_data()
    if df is None or df.empty:
        st.error("Could not load the dataset.")
        return

    st.markdown("<div style='padding-top: 10px;'></div>", unsafe_allow_html=True)

    if menu_choice == "Home Page":
        show_home_page()
    elif menu_choice == "Analysis Hub" or menu_choice == "Select a Tool":
        show_analysis_hub(df)
    
    # Route pour l'analyse unique
    elif menu_choice == "Analysis":
        show_global_analysis_page()
        
    elif menu_choice == "Basic Exploratory Analysis":
        show_base_analysis_page(df)
    else:
        show_home_page()