#new function
#Simple Lifetime Value (LTV) calculation.

#This function estimates the long-term value of a customer using the formula:

#LTV = Expected_Annual_Profit / Churn_Probability
#where:
#- Expected_Annual_Profit is the average profit you earn from this customer per year.
#- Churn_Probability is the probability that the customer will leave (cancel) in a given year (e.g. 5% churn → 0.05).
#The idea is that if a customer is unlikely to churn,they are expected to stay longer,so their lifetime value is higher. 
#For example,