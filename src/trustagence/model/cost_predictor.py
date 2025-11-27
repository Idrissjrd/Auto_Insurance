"""
Streamlit Page: Expected Cost Predictor (for Insurer)
This script loads the full two-part (Frequency-Severity) model
to predict the expected annual cost for a client and calculates profitability.

It automatically fetches the Proposed Premium from the premium_predictor model,
and now includes a prediction for Policy Lapse Risk (Churn) and also LTV calculation (Expected Profit / Churn Probability).
"""

from __future__ import annotations
from pathlib import Path
import re
import joblib
import pandas as pd
import streamlit as st
import numpy as np
import statsmodels.api as sm

from src.trustagence.model_work.LTV_calculation import calculate_ltv