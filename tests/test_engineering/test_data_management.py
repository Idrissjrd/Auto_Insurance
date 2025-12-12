import unittest
from datetime import date

import pandas as pd

from src.trustagence.engineering.data_management import data_management


class TestEngineering(unittest.TestCase):
    """Tests for the engineering() function."""

    def test_returns_dataframe(self):
        """Check if the functions give an dataframe as output"""
        data = data_management()

        expected_output = pd.DataFrame
        result = isinstance(data, expected_output)

        self.assertEqual(result, True)

    def test_column_names_are_lowercase(self):
        """Check if columns are in lower srting"""
        data = data_management()

        columns = list(data.columns)
        expected_output = [col.lower() for col in columns]

        self.assertEqual(columns, expected_output)

    def test_date_columns_are_python_dates(self):
        """
        Check if date columns are in datetime type
        """
        data = data_management()

        date_columns = [
            "date_start_contract",
            "date_last_renewal",
            "date_next_renewal",
            "date_birth",
            "date_driving_licence",
            "date_lapse",
        ]

        for col in date_columns:
            with self.subTest(column=col):
                # Check if the column exists
                expected_output_column_exists = True
                result_column_exists = col in data.columns
                self.assertEqual(result_column_exists, expected_output_column_exists)

                if result_column_exists:
                    # We get an unvaniched value
                    non_null_values = data[col].dropna()
                    if not non_null_values.empty:
                        value = non_null_values.iloc[0]
                        expected_output_is_date = True
                        result_is_date = isinstance(value, date)

                        self.assertEqual(result_is_date, expected_output_is_date)

    def test_type_fuel_encoding(self):
        """
        Check if type_fuel only takes value 0,1 and 2.
        """
        data = data_management()

        if "type_fuel" in data.columns:
            unique_values = set(data["type_fuel"].dropna().unique().tolist())
            allowed_values = {0, 1, 2}

            expected_output = True
            result = unique_values.issubset(allowed_values)

            self.assertEqual(result, expected_output)

    def test_no_empty_dataframe(self):
        """Check if the dataframe is empty"""
        data = data_management()

        expected_output_non_empty = True
        result_non_empty = (data.shape[0] > 0) and (data.shape[1] > 0)

        self.assertEqual(result_non_empty, expected_output_non_empty)


if __name__ == "__main__":
    unittest.main()
