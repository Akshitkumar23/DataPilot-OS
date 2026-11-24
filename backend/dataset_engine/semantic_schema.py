"""
DataPilot OS — Semantic Schema Analyzer.
Infers semantic types from data patterns, cardinalities, distributions, and tokenized column names.
Semantic type inference is critical for dataset-aware code generation and automated profiling.
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Dict, List, Optional, Set

import pandas as pd


class SemanticType(str, Enum):
    """Enumeration of inferred semantic data types."""
    IDENTIFIER = "IDENTIFIER"
    DATETIME = "DATETIME"
    CATEGORICAL = "CATEGORICAL"
    NUMERIC_MEASURE = "NUMERIC_MEASURE"
    MONETARY = "MONETARY"
    PERCENTAGE = "PERCENTAGE"
    BOOLEAN = "BOOLEAN"
    TEXT = "TEXT"
    GEOSPATIAL = "GEOSPATIAL"
    UNKNOWN = "UNKNOWN"


class SemanticTypeInference:
    """
    Infers robust semantic roles for dataset series without brittle substring heuristics.
    Analyzes true value cardinality, uniqueness ratios, distributions, and token boundaries.
    """

    _ID_TOKENS: Set[str] = {
        "id", "uuid", "guid", "key", "pk", "fk", "sku", "ssn", "vin", "token", "hash"
    }
    _ID_SUFFIXES = ("_id", "_uuid", "_guid", "_key", "_pk", "_fk", "_token", "_code")

    _DATE_TOKENS: Set[str] = {
        "date", "datetime", "timestamp", "dob", "created", "updated", "time"
    }
    _DATE_SUFFIXES = ("_date", "_time", "_at", "_dt", "_ts")

    _MONETARY_TOKENS: Set[str] = {
        "price", "revenue", "cost", "amount", "salary", "tax", "fee", "spend",
        "budget", "gdp", "profit", "margin", "total", "income", "wage", "bonus",
        "fare", "payment", "balance", "sales"
    }
    _MONETARY_SUFFIXES = (
        "_price", "_cost", "_amount", "_revenue", "_fee", "_salary", "_usd",
        "_eur", "_gbp", "_inr", "_total"
    )

    _PERCENT_TOKENS: Set[str] = {
        "pct", "percent", "percentage", "ratio", "share", "proportion", "rate"
    }
    _PERCENT_SUFFIXES = ("_pct", "_percent", "_percentage", "_ratio", "_rate")

    _MEASURE_TOKENS: Set[str] = {
        "count", "qty", "quantity", "weight", "height", "width", "depth", "len",
        "length", "size", "score", "total", "num", "number", "volume", "speed",
        "temp", "temperature", "reading", "sensor", "val", "value", "density"
    }

    _GEO_LAT_TOKENS: Set[str] = {"lat", "latitude"}
    _GEO_LON_TOKENS: Set[str] = {"lon", "lng", "long", "longitude"}

    def _tokenize_name(self, col_name: str) -> Set[str]:
        """Extract individual word tokens from column name using alphanumeric boundaries."""
        name = str(col_name).strip().lower()
        return set(re.findall(r"[a-z0-9]+", name))

    def infer(self, series: pd.Series, col_name: str) -> SemanticType:
        """
        Infer the semantic type of a pandas Series using distribution, cardinality, and tokens.
        Never relies on unanchored substring searches like `'id' in col_name`.
        """
        col_name_lower = str(col_name).strip().lower()
        tokens = self._tokenize_name(col_name_lower)

        # 0. Handle completely empty or all-null series gracefully
        clean_series = series.dropna()
        clean_len = len(clean_series)

        if clean_len == 0:
            if pd.api.types.is_datetime64_any_dtype(series):
                return SemanticType.DATETIME
            if pd.api.types.is_bool_dtype(series):
                return SemanticType.BOOLEAN
            if col_name_lower in self._ID_TOKENS or col_name_lower.endswith(self._ID_SUFFIXES):
                return SemanticType.IDENTIFIER
            return SemanticType.UNKNOWN

        n_unique = clean_series.nunique()
        unique_ratio = n_unique / clean_len if clean_len > 0 else 0.0
        is_numeric = pd.api.types.is_numeric_dtype(series)

        # 1. Check for Boolean (dtype check or binary flag value sets)
        if pd.api.types.is_bool_dtype(series):
            return SemanticType.BOOLEAN

        if n_unique <= 2:
            unique_vals = set(clean_series.unique())
            if unique_vals.issubset({0, 1}) or unique_vals.issubset({0.0, 1.0}) or unique_vals.issubset({True, False}):
                # Numeric binary flags: check if token indicates a flag or if boolean values
                if unique_vals.issubset({True, False}):
                    return SemanticType.BOOLEAN
                if tokens & {"is", "has", "flag", "active", "enabled", "valid", "deleted", "bool"} or col_name_lower.startswith(("is_", "has_")):
                    return SemanticType.BOOLEAN
                if clean_len >= 5 and unique_vals.issubset({0, 1}) and not is_numeric:
                    return SemanticType.BOOLEAN
            str_vals = set(clean_series.astype(str).str.strip().str.lower().unique())
            if str_vals.issubset({"true", "false", "t", "f", "yes", "no", "y", "n"}):
                return SemanticType.BOOLEAN

        # 2. Check for Datetime (native dtype or parseable date string patterns)
        if pd.api.types.is_datetime64_any_dtype(series):
            return SemanticType.DATETIME

        has_date_context = bool(tokens & self._DATE_TOKENS or col_name_lower.endswith(self._DATE_SUFFIXES))
        if series.dtype == "object" or isinstance(series.dtype, pd.StringDtype):
            sample_str = clean_series.head(20).astype(str).str.strip()
            # ISO-8601 or common slash/dash date patterns
            date_pattern = r"^(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})"
            if sample_str.str.match(date_pattern).all():
                return SemanticType.DATETIME
            if has_date_context and not sample_str.empty:
                try:
                    pd.to_datetime(sample_str, errors="raise")
                    return SemanticType.DATETIME
                except Exception:
                    pass

        # 3. Check for Geospatial (numeric coordinates within physical boundaries)
        if is_numeric:
            if (tokens & self._GEO_LAT_TOKENS or col_name_lower in self._GEO_LAT_TOKENS) and clean_series.between(-90.0, 90.0).all():
                return SemanticType.GEOSPATIAL
            if (tokens & self._GEO_LON_TOKENS or col_name_lower in self._GEO_LON_TOKENS) and clean_series.between(-180.0, 180.0).all():
                return SemanticType.GEOSPATIAL

        # 4. Check for Identifiers (high uniqueness ratio + discrete ID context or UUID format)
        is_id_name = bool(tokens & self._ID_TOKENS or col_name_lower.endswith(self._ID_SUFFIXES))
        if is_id_name and (unique_ratio >= 0.90 or n_unique == clean_len):
            return SemanticType.IDENTIFIER

        if unique_ratio == 1.0 and clean_len >= 10:
            if series.dtype == "object":
                sample_str = clean_series.head(20).astype(str)
                # Check for UUID format (32 hex chars with optional hyphens)
                uuid_pattern = r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
                if sample_str.str.match(uuid_pattern).all():
                    return SemanticType.IDENTIFIER

        # 5. Check for Percentage (numeric bounded context)
        if is_numeric:
            is_percent_token = bool(tokens & self._PERCENT_TOKENS or col_name_lower.endswith(self._PERCENT_SUFFIXES))
            if is_percent_token:
                if (clean_series >= 0).all() and ((clean_series <= 1.0).all() or (clean_series <= 100.0).all()):
                    return SemanticType.PERCENTAGE

        # 6. Check for Monetary (numeric with financial semantic context)
        if is_numeric:
            is_monetary_token = bool(tokens & self._MONETARY_TOKENS or col_name_lower.endswith(self._MONETARY_SUFFIXES))
            if is_monetary_token:
                return SemanticType.MONETARY

        # 7. Check for Numeric Measure vs Numeric Categorical (e.g. status codes 1, 2, 3)
        if is_numeric:
            has_measure_token = bool(tokens & self._MEASURE_TOKENS)
            if not has_measure_token and n_unique <= 5 and clean_len >= 50 and pd.api.types.is_integer_dtype(series):
                return SemanticType.CATEGORICAL
            return SemanticType.NUMERIC_MEASURE

        # 8. Check for Categorical vs Free Text
        if isinstance(series.dtype, pd.CategoricalDtype):
            return SemanticType.CATEGORICAL

        if series.dtype == "object" or isinstance(series.dtype, pd.StringDtype):
            sample_str = clean_series.head(50).astype(str)
            avg_char_len = sample_str.str.len().mean() if len(sample_str) > 0 else 0
            if avg_char_len > 60:
                return SemanticType.TEXT
            if n_unique <= 50 or unique_ratio < 0.20:
                return SemanticType.CATEGORICAL
            return SemanticType.TEXT

        return SemanticType.UNKNOWN

    def infer_all(self, df: pd.DataFrame) -> Dict[str, SemanticType]:
        """Infer semantic types across all columns of a dataframe."""
        results: Dict[str, SemanticType] = {}
        for col in df.columns:
            results[str(col)] = self.infer(df[col], str(col))
        return results

    def get_measure_columns(self, df: pd.DataFrame) -> List[str]:
        """Return names of all columns inferred as quantitative continuous measures."""
        inferred = self.infer_all(df)
        return [
            col for col, sem_type in inferred.items()
            if sem_type in (SemanticType.NUMERIC_MEASURE, SemanticType.MONETARY, SemanticType.PERCENTAGE)
        ]

    def get_dimension_columns(self, df: pd.DataFrame) -> List[str]:
        """Return names of all columns inferred as categorical or qualitative dimensions."""
        inferred = self.infer_all(df)
        return [
            col for col, sem_type in inferred.items()
            if sem_type in (SemanticType.CATEGORICAL, SemanticType.TEXT, SemanticType.BOOLEAN, SemanticType.GEOSPATIAL)
        ]

    def get_datetime_columns(self, df: pd.DataFrame) -> List[str]:
        """Return names of all columns inferred as date or timestamp."""
        inferred = self.infer_all(df)
        return [col for col, sem_type in inferred.items() if sem_type == SemanticType.DATETIME]

    def get_identifier_columns(self, df: pd.DataFrame) -> List[str]:
        """Return names of all columns inferred as primary or foreign identifiers."""
        inferred = self.infer_all(df)
        return [col for col, sem_type in inferred.items() if sem_type == SemanticType.IDENTIFIER]
