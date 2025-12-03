import streamlit as st
import pandas as pd
import os
import base64
from pathlib import Path

# base
from trustagence.analysis.search_by_power import search_by_power
from trustagence.analysis.search_by_type_and_power import search_by_type_and_power
from trustagence.analysis.variable_analysis import variable_analysis
from trustagence.analysis.bivariate_analysis import bivariate_analysis
from trustagence.analysis.search_by_vehicle_type import search_by_vehicle_type
from trustagence.engineering.load_data import load_data

# prediction
from trustagence.model.premium_predictor import premium_predictor  # 1
from trustagence.model.cost_predictor import cost_predictor  # 2
from trustagence.model.churn_predictor import churn_predictor  # 3


def get_base64_image(image_path_relative):
    project_root = Path(os.getcwd())
    absolute_logo_path = project_root / image_path_relative

    with open(absolute_logo_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()


def load_css(file_path_relative):
    project_root = Path(os.getcwd())
    absolute_css_path = project_root / file_path_relative

    with open(absolute_css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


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
                    <li><strong style="color: #333; font-weight: 700;">Predictive Modeling:</strong> Premium pricing is powered by a <strong>Gamma GLM</strong> with log link and BIC-selected features, claim severity is predicted with a <strong>two-stage LightGBM</strong> model, and lapse probability is estimated with a <strong>Random Forest classifier</strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- PAGE HUB D'ANALYSE ---


def show_analysis_hub(df: pd.DataFrame) -> None:
    st.title("Analysis & Modeling Center Overview")
    st.markdown("---")
    st.markdown(
        """
        <p style='font-size: 1.1rem; color: #495057; text-align: justify;'>
        Welcome to the Analysis Hub, your central command for data exploration and prediction. Here you can launch three primary <strong style='font-weight: 700;'>Predictive Models</strong> to assess financial risk and customer behavior, or dive deep into the data structure using the <strong style='font-weight: 700;'>Basic Exploratory Analysis</strong> tools. Select your desired tool from the sidebar menu to begin the analysis.
        </p>
        """,
        unsafe_allow_html=True,
    )

    card_style = "padding: 20px; border-radius: 12px; background-color: #FFFFFF; box-shadow: 0 4px 10px rgba(0, 0, 0, 0.05); min-height: 250px;"

    # Section 1: Predictive Models
    st.subheader("Predictive Models")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"<div style='{card_style}'><h4>Insurance Premium Prediction</h4><p style='text-align: justify;'>Estimate the insurance premium for a new policy using a <strong style='color:#007AFF;'>Generalized Linear Model (Gamma)</strong> with log link and BIC-optimized features. This model ensures stable, interpretable, and actuarially robust pricing decisions.</p></div>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"<div style='{card_style}'><h4>Claim Cost Severity Prediction</h4><p style='text-align: justify;'>Predict the potential total cost severity of future claims using the high-performance <strong style='color:#007AFF;'>LightGBM Regressor</strong> (two-stage model: Probability × Severity). Essential for precise risk provisioning and actuarial reserves.</p></div>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"<div style='{card_style}'><h4>Policy Lapse Risk Evaluation</h4><p style='text-align: justify;'>Assess contract cancellation likelihood using a <strong style='color:#007AFF;'>Random Forest Classifier</strong>. This model supports targeted retention strategies and early-warning detection of high-risk policyholders.</p></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Section 2: Exploratory Tools
    st.subheader("Exploratory Tools")
    st.markdown(
        f"""
        <div style='{card_style}; border: 1px solid #34C759; background-color: #f6fff8;'>
            <h4>Basic Exploratory Analysis</h4>
            <p style='text-align: justify;'>Access detailed descriptive statistics, bivariate plots, and customized risk profiles. This foundation is key to understanding the underlying structure of the data and includes tools for <strong style='color:#34C759;'>Univariate, Bivariate, Power, and Vehicle Type Analyses</strong>. This ensures that all data patterns are fully explored before and after modeling.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_base_analysis_page(df: pd.DataFrame) -> None:
    st.title("Exploratory Dataset Analysis")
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


def show_global_analysis_page():
    st.title("Global Risk & Profitability Analysis")
    
    st.markdown(
        """
        <div style='
            padding: 20px;
            margin-bottom: 25px;
            border-radius: 10px;
            border-left: 5px solid #007AFF;
            background-color: #F0F2F6;
            box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        '>
            <h4 style='color: #007AFF; margin-top: 0;'>How the Unified Prediction Engine Works</h4>
            <p style='font-size: 0.95rem; margin-bottom: 10px;'>
                This interface aggregates three advanced actuarial models into a single workflow to provide a 360° view of the policyholder:
            </p>
            <ul style='font-size: 0.95rem; margin-bottom: 0;'>
                <li><strong>Premium Calculation:</strong> Uses a <em>Gamma GLM</em> to determine the fair market price based on risk factors.</li>
                <li><strong>Severity Prediction:</strong> Uses a <em>Two-stage LightGBM</em> (Frequency × Cost) to estimate potential claim costs.</li>
                <li><strong>Churn Risk:</strong> Uses a <em>Random Forest Classifier</em> to calculate the probability of policy lapse.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    cost_predictor()

# --- ROUTER PRINCIPAL ---


def run_dashboard() -> None:
    configure_page()

    menu_choice = display_sidebar()

    df = load_data()
    if df is None or df.empty:
        st.error("⚠️ Could not load the dataset.")
        return

    st.markdown("<div style='padding-top: 10px;'></div>", unsafe_allow_html=True)

    if menu_choice == "Home Page":
        show_home_page()
    elif menu_choice == "Analysis Hub" or menu_choice == "Select a Tool":
        show_analysis_hub(df)
    elif menu_choice == "Insurance Premium Prediction":
        st.title("Model: Insurance Premium Prediction")
        premium_predictor()
    elif menu_choice == "Claim Cost Severity Prediction":
        st.title("Model: Claim Cost Severity Prediction")
        cost_predictor()
    elif menu_choice == "Policy Lapse Risk Evaluation":
        st.title("Model: Policy Lapse Risk Evaluation")
        churn_predictor()
    elif menu_choice == "Basic Exploratory Analysis":
        show_base_analysis_page(df)
    else:
        show_home_page()
