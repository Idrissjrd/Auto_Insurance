import streamlit as st
import pandas as pd
import os
import base64
from pathlib import Path

# Base analysis tools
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

    # Hide default footer
    st.markdown("<style>footer {visibility: hidden;}</style>", unsafe_allow_html=True)


def display_sidebar():
    logo_path = "assets/logo/logo_trustagence.png"
    try:
        st.sidebar.image(logo_path, width=150)
    except FileNotFoundError:
        st.sidebar.error("Logo not found.")

    menu_selection = st.sidebar.selectbox(
        "Navigate Sections:", ["Home Page", "Analysis Hub"]
    )

    if menu_selection == "Analysis Hub":
        analysis_choice = st.sidebar.selectbox(
            "Choose a Tool:",
            ["Select a Tool", "Analysis", "Basic Exploratory Analysis"],
        )
        return analysis_choice

    return menu_selection


# --- PAGE D'ACCUEIL (DESIGN AMÉLIORÉ) ---


def show_home_page() -> None:
    st.markdown("<br>", unsafe_allow_html=True)

    # Hero Section avec Titre Animé
    st.markdown(
        """
        <div style='text-align: center; padding: 50px 20px 30px 20px;'>
            <h1 style='font-size: 3.8rem; letter-spacing: -1.5px; line-height: 1.1; margin-bottom: 20px;'>
                <span class='hero-gradient-text'>Optimize Your Risk,<br>Maximize Your Trust</span>
            </h1>
            <p style='font-size: 1.25rem; color: #86868b; max-width: 750px; margin: 0 auto; font-weight: 400;'>
                Advanced actuarial analytics and predictive modeling for precise pricing,
                claim severity estimation, and churn risk management.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Les 3 Colonnes Animées (Feature Cards)
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            """
            <div class='feature-card'>
                <h4>Predictive Accuracy</h4>
                <p>Leveraging GLM and LightGBM models to deliver scientifically backed premium and cost estimations.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class='feature-card'>
                <h4>Risk Profiling</h4>
                <p>Deep segmentation of driver behaviors and vehicle characteristics to identify profitable segments.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            """
            <div class='feature-card'>
                <h4>Strategic Insight</h4>
                <p>Unified dashboarding to transform raw insurance data into actionable business intelligence.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br><br>", unsafe_allow_html=True)

    # Methodology Section (Reste propre et statique pour le contraste)
    col_spacer_l, col_main, col_spacer_r = st.columns([1, 6, 1])
    with col_main:
        st.markdown(
            """
            <div class='home-card' style='
                padding: 40px;
                border-radius: 16px;
                background-color: #FFFFFF;
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.04);
                border: 1px solid #F0F0F0;
            '>
                <h3 style='font-weight: 700; color: #007AFF; margin-top: 0; margin-bottom: 20px;'>Methodology & Pipeline</h3>
                <p style="color: #495057; line-height: 1.7; margin-bottom: 30px;">
                    The core of this application is built on a robust data science workflow, ensuring reliability from data ingestion to final prediction:
                </p>
                <div style="display: flex; gap: 30px; flex-wrap: wrap; justify-content: space-between;">
                    <div style="flex: 1; min-width: 200px;">
                        <strong style="color: #1C1C1E; font-size: 1.1rem;">1. Exploratory Analysis</strong><br>
                        <span style="font-size: 0.95rem; color: #666;">Distribution checks and correlation studies.</span>
                    </div>
                    <div style="flex: 1; min-width: 200px;">
                        <strong style="color: #1C1C1E; font-size: 1.1rem;">2. Feature Engineering</strong><br>
                        <span style="font-size: 0.95rem; color: #666;">Advanced encoding and variable scaling.</span>
                    </div>
                    <div style="flex: 1; min-width: 200px;">
                        <strong style="color: #1C1C1E; font-size: 1.1rem;">3. Multi-Model Stack</strong><br>
                        <span style="font-size: 0.95rem; color: #666;">Gamma GLM, LightGBM, and Random Forest.</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- PAGE HUB D'ANALYSE ---


def show_analysis_hub(df: pd.DataFrame) -> None:
    st.markdown(
        "<h1 style='text-align: center; font-size: 2.8rem; margin-bottom: 10px;'><span class='gradient-text'>Analysis & Modeling Center</span></h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align: center; color: #86868b; margin-bottom: 50px; font-size: 1.1rem;'>Central command for predictive intelligence and data exploration.</p>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    # Global Prediction Engine Card
    with col1:
        st.markdown(
            """
            <div class='hub-card'>
                <h3 style="margin-top: 0; color: #007AFF;">Global Prediction Engine</h3>
                <h4 style="margin: 10px 0; color: #1C1C1E; font-size: 1.1rem;">Unified Risk & Profitability Analysis</h4>
                <p style='text-align: justify; color: #495057; font-size: 0.95rem; line-height: 1.6;'>
                    Launch the comprehensive analysis tool. This unified model simultaneously predicts <strong>Insurance Premium</strong>, <strong>Claim Severity</strong>, and <strong>Churn Risk</strong> to provide a complete financial overview (LTV & Profitability).
                </p>
                <div style="margin-top: 25px; font-weight: 600; color: #007AFF; font-size: 0.9rem; letter-spacing: 0.5px;">
                    ACCESS TOOL &rarr;
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Exploratory Tools Card
    with col2:
        st.markdown(
            """
            <div class='hub-card' style='border-left: 5px solid #34C759 !important;'>
                <style>.hub-card:hover::before { background: #34C759 !important; }</style>
                <h3 style="margin-top: 0; color: #34C759;">Exploratory Tools</h3>
                <h4 style="margin: 10px 0; color: #1C1C1E; font-size: 1.1rem;">Basic Exploratory Analysis</h4>
                <p style='text-align: justify; color: #495057; font-size: 0.95rem; line-height: 1.6;'>
                    Access detailed descriptive statistics, bivariate plots, and customized risk profiles. This foundation is key to understanding the underlying structure of the data using <strong>Univariate, Bivariate & Power Analyses</strong>.
                </p>
                <div style="margin-top: 25px; font-weight: 600; color: #34C759; font-size: 0.9rem; letter-spacing: 0.5px;">
                    EXPLORE DATA &rarr;
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        "<h3 style='text-align: center; margin-bottom: 30px; color: #333;'>Underlying Predictive Intelligence</h3>",
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)

    with m1:
        st.markdown(
            """
            <div class='model-step-card'>
                <h4 style='color: #1C1C1E; margin-bottom: 10px;'>Premium Pricing</h4>
                <p style='font-size: 0.9rem; color: #666; line-height: 1.5;'>
                    Powered by a <strong>Gamma GLM</strong> (Generalized Linear Model) with log link and BIC-optimized features for actuarially fair pricing.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m2:
        st.markdown(
            """
            <div class='model-step-card'>
                <h4 style='color: #1C1C1E; margin-bottom: 10px;'>Claim Severity</h4>
                <p style='font-size: 0.9rem; color: #666; line-height: 1.5;'>
                    Estimated using a <strong>Two-stage LightGBM</strong> approach (Frequency × Severity) to predict total expected cost with high precision.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m3:
        st.markdown(
            """
            <div class='model-step-card'>
                <h4 style='color: #1C1C1E; margin-bottom: 10px;'>Churn Risk</h4>
                <p style='font-size: 0.9rem; color: #666; line-height: 1.5;'>
                    Calculated via a <strong>Random Forest Classifier</strong> to assess the likelihood of policy lapse and inform retention strategies.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def show_global_analysis_page():
    st.markdown(
        """
        <h1 style='margin-bottom: 25px;'>
            <span class='hero-gradient-text'>Global Risk & Profitability Analysis</span>
        </h1>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style='
            padding: 20px;
            margin-bottom: 25px;
            border-radius: 10px;
            border-left: 5px solid #007AFF;
            background-color: #F8F9FA;
            box-shadow: 0 2px 5px rgba(0,0,0,0.03);
        '>
            <h4 style='color: #007AFF; margin-top: 0; margin-bottom: 10px;'>About the Unified Prediction Engine</h4>
            <p style='font-size: 0.95rem; margin-bottom: 10px; color: #444;'>
                This interface aggregates three advanced actuarial models into a single workflow to provide a 360° view of the policyholder:
            </p>
            <ul style='font-size: 0.95rem; margin-bottom: 0; color: #555;'>
                <li><strong>Premium Calculation:</strong> Fair market price based on risk factors (Gamma GLM).</li>
                <li><strong>Severity Prediction:</strong> Potential claim cost estimation (Two-stage LightGBM).</li>
                <li><strong>Churn Risk:</strong> Probability of policy lapse (Random Forest).</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cost_predictor()


def show_base_analysis_page(df: pd.DataFrame) -> None:
    st.markdown(
        """
        <h1 style='margin-bottom: 10px;'>
            <span class='hero-gradient-text'>Exploratory Dataset Analysis</span>
        </h1>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    menu = st.selectbox(
        "Choose an analysis type:",
        [
            "Univariate Analysis (Variable Exploration)",
            "Bivariate Analysis (Variable Relationships)",
            "Analysis by Vehicle Power",
            "Analysis by Vehicle Type",
            "Analysis by Type and Power",
        ],
    )

    st.divider()

    if menu == "Univariate Analysis (Variable Exploration)":
        variable_analysis(df)
    elif menu == "Bivariate Analysis (Variable Relationships)":
        bivariate_analysis(df)
    elif menu == "Analysis by Vehicle Power":
        search_by_power(df)
    elif menu == "Analysis by Vehicle Type":
        search_by_vehicle_type(df)
    elif menu == "Analysis by Type and Power":
        search_by_type_and_power(df)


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
    elif menu_choice == "Analysis":
        show_global_analysis_page()
    elif menu_choice == "Basic Exploratory Analysis":
        show_base_analysis_page(df)
    else:
        show_home_page()


run_dashboard()
