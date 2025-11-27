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

    Parameters
    ----------
    expected_profit : float
        Annual expected profit per customer.
    churn_probability : float
        Probability (0–1) that the customer will churn.

    Returns
    -------
    float
        Estimated Lifetime Value.
    """

    if churn_probability <= 0:
        # Avoid infinite or invalid values
        churn_probability = 0.01

    if churn_probability > 1:
        raise ValueError("Churn probability must be between 0 and 1.")

    return expected_profit / churn_probability
if expected_profit < 0:
        raise ValueError("Expected profit cannot be negative.")

