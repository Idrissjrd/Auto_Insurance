"""
Unit Test for the Shared Preprocessing (it works for all the modls) Script
"""

import unittest
import pandas as pd
import numpy as np
import sys
from pathlib import Path


ROOT_DIR = str(Path(__file__).resolve().parents[3])
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)


try:
    from trustagence.model_work.preprocessing import preprocess_data_for_modeling
except ImportError as e:
    print(f"Error: Could not import preprocessing module. {e}")
    sys.exit(1)


class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        """Create a small, consistent mock DataFrame for all tests."""
        self.mock_data = pd.DataFrame(
            {
                "date_birth": [
                    "1990-01-01",
                    "1985-01-01",
                    "2000-01-01",
                    "1992-01-01",
                    "1995-01-01",
                ],
                "year_matriculation": [2010, 2015, 2020, 2018, 2019],
                "date_driving_licence": [
                    "2008-01-01",
                    "2005-01-01",
                    "2018-01-01",
                    "2010-01-01",
                    "2015-01-01",
                ],
                "n_claims_history": [0, 1, 0, 3, 0],
                "r_claims_history": [0.0, 0.1, 0.0, 0.3, 0.0],
                "area": [0, 1, 1, 0, 1],
                "type_risk": [3, 3, 1, 2, 3],
                "value_vehicle": [15000, 25000, 30000, 18000, 22000],
                "premium": [300, 400, 500, 350, 450],
                "lapse": [0, 1, 2, 7, np.nan],
                "cost_claims_year": [0, 1500, 0, 300, 0],
            }
        )

    def test_return_shape_and_types(self):
        """Test that the function returns the 6 correct objects."""
        result = preprocess_data_for_modeling(self.mock_data, target_column="premium")

        self.assertEqual(len(result), 6)

        self.assertIsInstance(result[0], pd.DataFrame)
        self.assertIsInstance(result[1], pd.DataFrame)
        self.assertIsInstance(result[2], pd.Series)
        self.assertIsInstance(result[3], pd.Series)
        self.assertIsNotNone(result[4])
        self.assertIsInstance(result[5], list)

    def test_lapse_model_preprocessing(self):
        """Test the logic for the CHURN (lapse) model."""
        X_train, X_test, y_train, y_test, _, features = preprocess_data_for_modeling(
            self.mock_data, target_column="lapse"
        )

        # 1. Test Split: Check that total samples match original data
        self.assertEqual(len(y_train) + len(y_test), 4)

        # 2. Test Binarization: Check that 'lapse' values (2, 7) were converted to 1
        all_y_values = pd.concat([y_train, y_test])
        self.assertTrue(all(all_y_values.isin([0, 1])))
        self.assertEqual(all_y_values.sum(), 3)  # (1, 2, 7) all became 1

        # 3. Test Feature Leakage: Check that 'n_claims_history' is KEPT
        self.assertIn("n_claims_history", features)
        self.assertIn("r_claims_history", features)

    def test_cost_model_preprocessing(self):
        """Test the logic for the COST (cost_claims_year) model."""

        # Create a new target for the Frequency model
        mock_df_cost = self.mock_data.copy()
        mock_df_cost["had_a_claim"] = (mock_df_cost["cost_claims_year"] > 0).astype(int)

        X_train, X_test, y_train, y_test, _, features = preprocess_data_for_modeling(
            mock_df_cost, target_column="had_a_claim"
        )

        # 1. Test Feature Leakage: Check that 'n_claims_history' is DROPPED
        self.assertNotIn("n_claims_history", features)
        self.assertNotIn("r_claims_history", features)

        # 2. Test that other features are still there
        self.assertIn("driver_age", features)
        self.assertIn("value_vehicle", features)


if __name__ == "__main__":
    unittest.main()
