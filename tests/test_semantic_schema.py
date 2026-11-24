"""
Unit and Adversarial Test Suite for Semantic Schema Inference Engine.
Verifies robust semantic classification based on distributions, cardinalities,
and token boundaries without brittle substring false positives.
"""
import numpy as np
import pandas as pd
import pytest

from backend.dataset_engine.semantic_schema import SemanticType, SemanticTypeInference


@pytest.fixture
def analyzer():
    return SemanticTypeInference()


class TestSemanticTypeInferenceNoSubstringBypasses:
    """Ensure substring keywords like 'id', 'cat', 'rate', 'date' do not misclassify unrelated columns."""

    def test_words_containing_id_are_not_identifiers(self, analyzer):
        """'humidity', 'liquid', 'Florida', 'idea' contain 'id' substring but are not identifiers."""
        n = 100
        df = pd.DataFrame({
            "humidity": [65.2, 70.1, 68.4, 65.2] * 25,
            "liquid_density": [0.998, 1.02, 0.995, 1.05] * 25,
            "idea_description": ["Idea Alpha", "Idea Beta", "Idea Gamma", "Idea Delta"] * 25,
        })
        assert analyzer.infer(df["humidity"], "humidity") == SemanticType.NUMERIC_MEASURE
        assert analyzer.infer(df["liquid_density"], "liquid_density") == SemanticType.NUMERIC_MEASURE
        assert analyzer.infer(df["idea_description"], "idea_description") == SemanticType.CATEGORICAL

    def test_words_containing_rate_are_not_percentage(self, analyzer):
        """'crate_weight' contains 'rate' but is a weight measure, not a percentage."""
        df = pd.DataFrame({
            "crate_weight_kg": [250.5, 320.0, 110.2, 450.8] * 25,
            "pirate_flag_count": [12, 15, 8, 22] * 25,
        })
        assert analyzer.infer(df["crate_weight_kg"], "crate_weight_kg") == SemanticType.NUMERIC_MEASURE
        assert analyzer.infer(df["pirate_flag_count"], "pirate_flag_count") == SemanticType.NUMERIC_MEASURE

    def test_words_containing_date_are_not_datetime(self, analyzer):
        """'candidate_name' contains 'date' but is a person's name."""
        df = pd.DataFrame({
            "candidate_name": ["Alice Smith", "Bob Jones", "Carol White"] * 30,
            "validation_score": [88.5, 92.1, 74.3] * 30,
        })
        assert analyzer.infer(df["candidate_name"], "candidate_name") in (SemanticType.CATEGORICAL, SemanticType.TEXT)
        assert analyzer.infer(df["validation_score"], "validation_score") == SemanticType.NUMERIC_MEASURE


class TestSemanticTypeInferenceCoreTypes:
    """Verify true semantic type classification against realistic enterprise distributions."""

    def test_identifier_inference(self, analyzer):
        """Columns with high cardinality and ID tokens are IDENTIFIER."""
        n = 100
        df = pd.DataFrame({
            "customer_id": [f"CUST-{i:05d}" for i in range(n)],
            "order_uuid": [f"12345678-abcd-ef01-2345-{i:012d}" for i in range(n)],
            "sku": [f"SKU-{i}" for i in range(n)],
        })
        assert analyzer.infer(df["customer_id"], "customer_id") == SemanticType.IDENTIFIER
        assert analyzer.infer(df["order_uuid"], "order_uuid") == SemanticType.IDENTIFIER
        assert analyzer.infer(df["sku"], "sku") == SemanticType.IDENTIFIER

    def test_datetime_inference(self, analyzer):
        """Native datetime64 or ISO date strings are DATETIME."""
        n = 60
        df = pd.DataFrame({
            "event_timestamp": pd.date_range("2026-01-01", periods=n, freq="h"),
            "created_at": ["2026-03-15", "2026-03-16", "2026-03-17"] * 20,
            "dob": ["1990-05-12", "1985-11-23", "2001-08-04"] * 20,
        })
        assert analyzer.infer(df["event_timestamp"], "event_timestamp") == SemanticType.DATETIME
        assert analyzer.infer(df["created_at"], "created_at") == SemanticType.DATETIME
        assert analyzer.infer(df["dob"], "dob") == SemanticType.DATETIME

    def test_monetary_inference(self, analyzer):
        """Financial numeric measures are MONETARY."""
        n = 100
        df = pd.DataFrame({
            "unit_price": [19.99, 49.50, 100.0, 5.25] * 25,
            "annual_revenue": [1500000.0, 2400000.0, 890000.0, 100000.0] * 25,
            "employee_salary": [75000, 92000, 110000, 80000] * 25,
        })
        assert analyzer.infer(df["unit_price"], "unit_price") == SemanticType.MONETARY
        assert analyzer.infer(df["annual_revenue"], "annual_revenue") == SemanticType.MONETARY
        assert analyzer.infer(df["employee_salary"], "employee_salary") == SemanticType.MONETARY

    def test_percentage_inference(self, analyzer):
        """Bounded [0, 1] or [0, 100] values with percent tokens are PERCENTAGE."""
        n = 100
        df = pd.DataFrame({
            "tax_rate": [0.05, 0.08, 0.12, 0.0] * 25,
            "churn_pct": [4.2, 5.8, 12.1, 0.5] * 25,
            "market_share": [0.35, 0.20, 0.45, 0.10] * 25,
        })
        assert analyzer.infer(df["tax_rate"], "tax_rate") == SemanticType.PERCENTAGE
        assert analyzer.infer(df["churn_pct"], "churn_pct") == SemanticType.PERCENTAGE
        assert analyzer.infer(df["market_share"], "market_share") == SemanticType.PERCENTAGE

    def test_geospatial_inference(self, analyzer):
        """Latitude [-90, 90] and longitude [-180, 180] numeric coordinates."""
        df = pd.DataFrame({
            "latitude": [37.7749, 40.7128, 51.5074, -33.8688],
            "longitude": [-122.4194, -74.0060, -0.1278, 151.2093],
        })
        assert analyzer.infer(df["latitude"], "latitude") == SemanticType.GEOSPATIAL
        assert analyzer.infer(df["longitude"], "longitude") == SemanticType.GEOSPATIAL

    def test_boolean_inference(self, analyzer):
        """Boolean dtypes, binary flags with flag names, and true/false string sets."""
        n = 100
        df = pd.DataFrame({
            "is_active": [1, 0, 1, 1, 0] * 20,
            "has_access": [True, False, True, False] * 25,
            "opt_in_flag": ["yes", "no", "yes", "yes"] * 25,
        })
        assert analyzer.infer(df["is_active"], "is_active") == SemanticType.BOOLEAN
        assert analyzer.infer(df["has_access"], "has_access") == SemanticType.BOOLEAN
        assert analyzer.infer(df["opt_in_flag"], "opt_in_flag") == SemanticType.BOOLEAN

    def test_categorical_vs_text_inference(self, analyzer):
        """Low cardinality strings are CATEGORICAL; long free text is TEXT."""
        df = pd.DataFrame({
            "status": ["PENDING", "APPROVED", "REJECTED"] * 30,
            "customer_review": [
                "The product arrived on time and was in perfect condition. Highly recommend to anyone looking for enterprise stability.",
                "Customer support was helpful, answered all queries regarding offline licensing within twenty minutes.",
                "Packaging was slightly torn but the hardware unit inside worked completely fine without any issues.",
            ] * 30,
        })
        assert analyzer.infer(df["status"], "status") == SemanticType.CATEGORICAL
        assert analyzer.infer(df["customer_review"], "customer_review") == SemanticType.TEXT


class TestSemanticTypeInferenceAdversarialEdgeCases:
    """Verify system stability under nulls, empty inputs, and unusual types."""

    def test_empty_dataframe(self, analyzer):
        """Empty dataframes must not raise ZeroDivisionError."""
        df = pd.DataFrame(columns=["id", "created_at", "amount", "status"])
        inferred = analyzer.infer_all(df)
        assert isinstance(inferred, dict)
        assert inferred["id"] == SemanticType.IDENTIFIER
        assert inferred["created_at"] == SemanticType.UNKNOWN
        assert inferred["amount"] == SemanticType.UNKNOWN

    def test_all_null_series(self, analyzer):
        """Series containing exclusively NaN / None values do not crash."""
        df = pd.DataFrame({
            "null_col": [None, np.nan, None],
            "null_id": [None, None, None],
        })
        assert analyzer.infer(df["null_col"], "null_col") == SemanticType.UNKNOWN
        assert analyzer.infer(df["null_id"], "null_id") == SemanticType.IDENTIFIER

    def test_helper_filter_methods(self, analyzer):
        """Verify get_measure_columns, get_dimension_columns, get_datetime_columns, get_identifier_columns."""
        df = pd.DataFrame({
            "user_id": [f"U-{i}" for i in range(50)],
            "created_at": ["2026-01-01"] * 50,
            "total_amount": [150.0] * 50,
            "vibration_hz": [45.2 + i * 0.1 for i in range(50)],
            "category": ["A", "B", "C", "A", "B"] * 10,
            "is_verified": [True, False] * 25,
        })
        measures = analyzer.get_measure_columns(df)
        dims = analyzer.get_dimension_columns(df)
        dts = analyzer.get_datetime_columns(df)
        ids = analyzer.get_identifier_columns(df)

        assert "total_amount" in measures
        assert "vibration_hz" in measures
        assert "category" in dims
        assert "is_verified" in dims
        assert "created_at" in dts
        assert "user_id" in ids
