    
# Car Insurance Analysis Application

## README Summary

- [Car Insurance Analysis Application](#car-insurance-analysis-application)
  - [README Summary](#readme-summary)
  - [Description](#description)
  - [Features](#features)
  - [Dataset](#dataset)
  - [Variable Descriptions](#variable-descriptions)
  - [Installation and Usage](#installation-and-usage)
    - [Method : Using Python and uv](#method--using-python-and-uv)
  - [Flowchart](#flowchart)
  - [Project Structure](#project-structure)
  - [CI/CD](#cicd)
  - [Team Members](#team-members)


## Description
This project was developed as part of the *Management of Digital Projects 2* course.  
It involves building an interactive Python application using **Streamlit** for exploring and analyzing a car insurance dataset.

to explore and analyze a car insurance dataset.

## Features

- Dataset: Motor Vehicle Insurance Data
- Features: interactive visualizations, filtering, basic statistical analysis
- Deployment: automated CI/CD with Docker

## Dataset

You can access the dataset [here](https://data.mendeley.com/datasets/5cxyb5fp4f/2?utm_source=search).  
Published on July 30, 2024, by Josep Lledo and Jose M. Pavià.
## Variable Descriptions

| **Variable**            | **Description** |
|--------------------------|-----------------|
| `id`                    | Unique customer ID. |
| `date_start_contract`   | Start date of the insurance contract. |
| `date_last_renewal`     | Date of the last contract renewal. |
| `date_next_renewal`     | Scheduled date for the next renewal. |
| `date_birth`            | Policyholder’s date of birth. |
| `date_driving_licence`  | Date the driving license was obtained. |
| `distribution_channel`  | Insurance distribution channel (e.g., agency, online). |
| `seniority`             | Contract seniority (in years). |
| `policies_in_force`     | Number of currently active policies. |
| `max_policies`          | Maximum number of policies held by the customer. |
| `max_products`          | Maximum number of insurance products subscribed. |
| `lapse`                 | Indicator of policy cancellation or termination (yes/no). |
| `date_lapse`            | Cancellation date, if applicable. |
| `payment`               | Payment method for the policy (monthly, annual, etc.). |
| `premium`               | Insurance premium amount. |
| `cost_claims_year`      | Total cost of claims for the current year. |
| `n_claims_year`         | Number of claims reported this year. |
| `n_claims_history`      | Total number of historical claims. |
| `r_claims_history`      | Total amount reimbursed over the claim history. |
| `type_risk`             | Type of insured risk (e.g., automobile, housing). |
| `area`                  | Customer’s geographical area. |
| `second_driver`         | Indicator of a second driver. |
| `year_matriculation`    | Vehicle registration year. |
| `power`                 | Vehicle power (in horsepower). |
| `cylinder_capacity`     | Engine displacement (in cm³). |
| `value_vehicle`         | Estimated value of the vehicle. |
| `n_doors`               | Number of doors on the vehicle. |
| `type_fuel`             | Type of fuel used by the vehicle (gasoline, diesel, electric, etc.). |
| `length`                | Vehicle length (in meters or centimeters, depending on the unit). |
| `weight`                | Vehicle weight (in kg). |


## Installation and Usage


### Method : Using Python and uv

1. **Install Python 3.13**
    Download and install from [Python.org](https://www.python.org/)

2. **Install uv**
    Follow instructions at uv docs : https://docs.astral.sh/ub

3. **Clone the repository**
    ```bash
    git clone https://gitlab-mi.univ-reims.fr/fade0003/management-des-projets-digitaux-2.git
    ```


4. **Navigate to the project directory**
    ```bash
    cd management-des-projets-digitaux-2    
    ```

5. **Install dependencies**
    ```bash
    uv sync --frozen
    ```

6. **Run the app**

    ```bash
    uv run streamlit run main.py
    ```

## Flowchart

![Flow](assets/docs/flowchart.png)

## Project Structure

```text

├── .devcontainer/                          # Centralized management of Docker files for development, build, and 
│   ├── .dockerignore                        # Files and folders to ignore when building the Docker image
│   ├── Dockerfile                           # Main Docker image for the project
│   ├── README.Docker.md                      # Documentation for containers and their usage
│   └── compose.yaml 
├── assets/                  
│   ├── logo/
│   │    └── logo_trustagence.png
│   └── style/
│       └── style.css
├── src/
|   ├── docs/
│   |     └─ flowchart.png                      # The flow chart of the website
│   ├── .dockerignore                         # Main application source code
│   ├── __init__.py                           # Initialization of the src package
│   ├── .gitkeep                              
│   ├── .DS_Store                              # macOS file (can be ignored)
│   ├── main.py                                # Streamlit entry point for the application
│   └── trustagence/                           # Main package containing all business functionalities
│       ├── __init__.py
│       ├── main_dashboard.py                 # Main Streamlit dashboard functions
│       ├── analysis/                         # Statistical analysis and data exploration
│       │   ├── __init__.py
│       │   ├── .gitkeep
│       │   ├── bivariate_analysis.py        # Bivariate variable analysis
│       │   ├── search_by_power.py           # Search by vehicle power
│       │   ├── search_by_type_and_power.py  # Search by type and power
│       │   ├── search_by_vehicle_type.py    # Search by vehicle type
│       │   └── variable_analysis.py         # Univariate variable analysis
│       ├── engineering/                      # Data preprocessing and feature engineering
│       │   ├── __init__.py
│       │   ├── .gitkeep
│       │   ├── engineering.py               # Feature engineering functions
│       │   └── load_data.py                 # Functions to load and clean data
│       ├── model/                            # Main predictive models
│       │   ├── __init__.py
│       │   ├── .gitkeep
│       │   ├── churn_predictor.py
│       │   ├── cost_predictor.py            # Cost prediction model
│       │   └── premium_predictor.py         # Premium prediction model
│       ├── model_work/                       # Experiments and models under development
│       │   ├── __init__.py
│       │   ├── .gitkeep
│       │   ├── docs/                         # Graphs and visuals from experiments
│       │   │   ├── lasso_coef_path.png
│       │   │   ├── lasso_coef_path_cost_claims.png
│       │   │   ├── lasso_coef_path_premium.png
│       │   │   ├── lasso_cv_curve.png
│       │   │   ├── lasso_cv_curve_cost_claims.png
│       │   │   └── lasso_cv_curve_premium.png
│       │   ├── bic_selection.py
│       │   ├── bic_selection_premium.py
│       │   ├── evaluate_final_cost_model.py
│       │   ├── evaluate_probability_model.py
│       │   ├── final_model_cost.py
│       │   ├── final_model_premium.py
│       │   ├── lasso_cost_year.py
│       │   ├── lasso_premium.py
│       │   ├── preprocessing.py
│       │   └── preprocessing_premium.py
│       ├── models_docs/                       # Saved models and preprocessing objects
│       │   ├── claim_classifier.joblib
│       │   ├── claim_classifier_lightgbm.joblib
│       │   ├── cost_model.pkl
│       │   ├── cost_model_features.json
│       │   ├── cost_preprocessor.joblib
│       │   ├── lasso_coef_path_severity.png
│       │   ├── lasso_cv_curve_servity.png
│       │   ├── log_logistic_regression_1.png
│       │   ├── premium_model.pkl
│       │   ├── premium_model_features.json
│       │   ├── premium_preprocessor.joblib
│       │   ├── preprocessor_lightgbm.joblib
│       │   ├── rf_chrun_model.pkl
│       │   ├── rf_chrun_model_features.json
│       │   ├── rf_chrun_model_roc_curve.png
│       │   ├── rf_chrun_preprocessor.joblib
│       │   ├── scaler.joblib
│       │   ├── severity_lasso.joblib
│       │   └── severity_lasso_joblib
│       └── tools/                             # Reusable utility functions
│           ├── __init__.py
│           ├── .gitkeep
│           └── utils.py
├── tests/                                    # Unit and integration tests
│   ├── __init__.py
│   ├── test_analysis/
│   │   ├── __init__.py
│   │   ├── .gitkeep
│   │   ├── test_bivariate_analysis.py
│   │   ├── test_search_by_power.py
│   │   ├── test_search_by_type_and_power.py
│   │   ├── test_search_by_vehicle_type.py
│   │   └── test_variable_analysis.py
│   ├── test_engineering/
│   │   ├── __init__.py
│   │   ├── .gitkeep
|   |   |── test_engineering.py
│   │   └── test_load_data.py
│   ├── test_model/
│   │   ├── __init__.py
│   │   ├── .gitkeep
│   │   └── test_premium_predictor.py
│   ├── test_model_work/
│   │   ├── __init__.py
│   │   └── .gitkeep
│   ├── test_tools/
│   │   ├── __init__.py
│   │   └── .gitkeep
│   └── test_main_dashboard.py
├── .gitignore                               # Files and folders ignored by Git
├── .gitlab-ci.yml                            # GitLab CI/CD pipeline configuration
├── .pre-commit-config.yaml                   # Pre-commit hook configuration
├── .python-version                            # Python version used in the project
├── pyproject.toml                             # Project dependencies and configuration
├── uv.lock                                   # Dependency lock file
├── README.md                                 # Main project documentation


```

## CI/CD
The project uses GitLab CI/CD and Docker to automate:
- Dependency installation
- Unit tests execution
- Docker container build and deployment
- Requires 'uv' for pipeline jobs
The pipeline is defined in .gitlab-ci.yml


## Team Members

- Timothe Fadenipo: Data Owner (Owner)
- Matthis Arvois: Data Engineer (Maintainer)
- Nikita Pomozov: Data Scientist (Developer)
- Rezi Sabashvilli: Interface Designer (Developer)
- Idriss Jourdan: Data Analyst (Developer)
- Charifatou Koudou kimba: Data Scientist (Developer)
