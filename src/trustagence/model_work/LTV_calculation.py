# new function
# Simple Lifetime Value (LTV) calculation.

# This function estimates the long-term value of a customer using the formula:

# LTV = Expected_Annual_Profit / Churn_Probability
# where:
# - Expected_Annual_Profit is the average profit you earn from this customer per year.
# - Churn_Probability is the probability that the customer will leave (cancel) in a given year (e.g. 5% churn → 0.05).
# The idea is that if a customer is unlikely to churn,they are expected to stay longer,so their lifetime value is higher.
# For example,a customer with €50 annual profit and a 5% churn probability (LTV ≈ 1000) is more valuable than a customer with €100 annual
# profit but a 60% churn probability (LTV ≈ 167).


def calculate_ltv(expected_profit, churn_probability):
    """
    Calculates Customer Lifetime Value.
    """

    # --- TYPE CHECKS ---
    if not isinstance(expected_profit, (int, float)):
        raise TypeError("Expected profit must be a number.")
    if not isinstance(churn_probability, (int, float)):
        raise TypeError("Churn probability must be numeric.")

    # --- VALUE CHECKS ---
    if expected_profit < 0:
        raise ValueError("Expected profit cannot be negative.")

    if churn_probability <= 0:
        churn_probability = 0.01

    if churn_probability > 1:
        raise ValueError("Churn probability must be between 0 and 1.")

    return expected_profit / churn_probability

