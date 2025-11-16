"""
Main Dashboard Router
Handles navigation between Client and Insurer sections.
"""

import streamlit as st
import pandas as pd
import os
import base64
from pathlib import Path

# Base analysis imports
from trustagence.analysis.search_by_power import search_by_power
from trustagence.analysis.search_by_type_and_power import search_by_type_and_power
from trustagence.analysis.variable_analysis import variable_analysis
from trustagence.analysis.bivariate_analysis import bivariate_analysis
from trustagence.analysis.search_by_vehicle_type import search_by_vehicle_type
from trustagence.engineering.load_data import load_data

# Model function imports
from trustagence.model.premium_predictor import premium_predictor
from trustagence.model.cost_predictor import cost_predictor
try:
    # Try to import the churn predictor
    from trustagence.model.churn_predictor import churn_predictor
except ImportError:
    # Create a placeholder if it doesn't exist
    def churn_predictor():
        st.error("Churn predictor UI function not found or contains an error.")
        st.warning("Please ensure 'src/trustagence/model/churn_predictor.py' exists and is correct.")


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

    try:
        load_css("assets/style/style.css")
    except Exception:
        st.warning("Could not load assets/style/style.css. Page may not render correctly.")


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
    except Exception:
        st.sidebar.error("Logo not found at assets/logo/logo_trustagence.png")

    # --- THIS IS THE NAVIGATION ---
    # We will have TWO select boxes.
    # 1. The main section
    # 2. The specific tool
    
    # We store the main page in session state
    if "page" not in st.session_state:
        st.session_state.page = "Home Page"
        
    st.session_state.page = st.sidebar.selectbox(
        "Navigate Sections:",
        [
            "Home Page",
            "Analysis Hub",
        ],
        key="page_selector" # Give it a key
    )

    analysis_choice = "Select a Tool" # Default
    
    if st.session_state.page == "Analysis Hub":
        analysis_choice = st.sidebar.selectbox(
            "Choose a Tool:",
            [
                "Select a Tool",
                "Insurance Premium Prediction",
                "Claim Cost Severity Prediction", # This is still mislabeled in your code
                "Policy Lapse Risk Evaluation",
                "Basic Exploratory Analysis",
            ],
            key="tool_selector" # Give it a key
        )
        # This is the important part. The 'menu_choice' is NOW the tool.
        return analysis_choice

    # If we are on the Home Page, just return "Home Page"
    return st.session_state.page


# --- PAGE D'ACCUEIL ---
def show_home_page() -> None:
    # ... (Your home page code is perfect, no changes needed) ...
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        """
        <h1 style='text-align: center; ...'>
            Optimize Your Risk, Maximize Your Trust
        </h1>
        ... (rest of your HTML) ...
        """,
        unsafe_allow_html=True,
    )
    col1, col2, col3 = st.columns([1, 4, 1])
    with col2:
        st.markdown(
            """
            <div class='home-card' style='...'>
            ... (rest of your HTML card) ...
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
        <p style='font-size: 1.1rem; ...'>
        Welcome to the Analysis Hub...
        </p>
        """,
        unsafe_allow_html=True,
    )

    # FIX for scrambled text: Use st.container() to stack cards
    # Your 'style.css' is breaking st.columns()
    card_style = "padding: 20px; border-radius: 12px; background-color: #FFFFFF; box-shadow: 0 4px 10px rgba(0, 0, 0, 0.05); min-height: 250px; margin-bottom: 20px;"

    # Section 1: Predictive Models
    st.subheader("Predictive Models")
    
    with st.container():
        st.markdown(
            f"<div style='{card_style}'><h4>Insurance Premium Prediction</h4>...</div>",
            unsafe_allow_html=True,
        )
    with st.container():
        st.markdown(
            f"<div style='{card_style}'><h4>Claim Cost Severity Prediction</h4>...</div>",
            unsafe_allow_html=True,
        )
    with st.container():
        st.markdown(
            f"<div style='{card_style}'><h4>Policy Lapse Risk Evaluation</h4>...</div>",
            unsafe_allow_html=True,
        )
    
    st.markdown("<br>", unsafe_allow_html=True)

    # Section 2: Exploratory Tools
    st.subheader("Exploratory Tools")
    st.markdown(
        f"""
        <div style='{card_style}; border: 1px solid #34C759; ...'>
            <h4>Basic Exploratory Analysis</h4>
            ...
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
    # ... (rest of your logic) ...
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
        st.error("⚠️ Could not load the dataset.")
        return

    st.markdown("<div style='padding-top: 10px;'></div>", unsafe_allow_html=True)

    # --- THIS IS THE FIX ---
    # The router logic is now fixed. It correctly checks the
    # 'menu_choice' and calls the right function.
    if menu_choice == "Home Page":
        show_home_page()
        
    elif menu_choice == "Analysis Hub":
        show_analysis_hub(df)
        
    elif menu_choice == "Select a Tool":
        # This is the default. We show the hub.
        show_analysis_hub(df)
        
    elif menu_choice == "Insurance Premium Prediction":
        st.title("Model: Insurance Premium Prediction")
        premium_predictor()
        
    elif menu_choice == "Claim Cost Severity Prediction":
        # Note: This is still mislabeled. It's the *Probability* model.
        st.title("Model: Claim Probability Prediction")
        cost_predictor()
        
    elif menu_choice == "Policy Lapse Risk Evaluation":
        st.title("Model: Policy Lapse Risk Evaluation")
        # This will call your new churn function
        churn_predictor()
        
    elif menu_choice == "Basic Exploratory Analysis":
        show_base_analysis_page(df)
        
    else:
        # Fallback to the home page
        show_home_page()