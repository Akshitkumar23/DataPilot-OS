"""Typed operator implementations (split from typed_operators.py)."""

from backend.ds_engine.operators.base import (
    BaseTypedOperator,
    OperatorOutput,
    _event_predicate_value_required,
)
from backend.ds_engine.operators.filters import (
    EventWindowAnalysisOperator,
    FilterSliceOperator,
)
from backend.ds_engine.operators.distribution import DistributionVarianceOperator
from backend.ds_engine.operators.aggregation import (
    CorrelationOperator,
    GroupAggregationOperator,
)
from backend.ds_engine.operators.anomaly import AnomalyDetectionOperator
from backend.ds_engine.operators.forecasting import TimeSeriesForecastOperator
from backend.ds_engine.operators.ml import ClusteringOperator, SupervisedMLOperator
from backend.ds_engine.operators.stats import (
    CategoricalOutcomeAssociationOperator,
    StatisticalTestOperator,
)
from backend.ds_engine.operators.dimred import (
    FeatureExplainabilityOperator,
    PCADimensionalityReductionOperator,
)
from backend.ds_engine.operators.autocorrelation import AutocorrelationOperator
from backend.ds_engine.operators.cleaning import (
    DataCleaningOperator,
    FeatureTransformationOperator,
)
from backend.ds_engine.operators.eda import ClarificationOperator, GeneralEDAOperator
from backend.ds_engine.operators.decomposition import TimeSeriesDecompositionOperator
from backend.ds_engine.operators.sql import GovernedSQLOperator
from backend.ds_engine.operators.registry import (
    TypedOperatorRegistry,
    _register_industry_ds_operators,
)

__all__ = [
    "BaseTypedOperator",
    "OperatorOutput",
    "_event_predicate_value_required",
    "FilterSliceOperator",
    "EventWindowAnalysisOperator",
    "DistributionVarianceOperator",
    "GroupAggregationOperator",
    "CorrelationOperator",
    "AnomalyDetectionOperator",
    "TimeSeriesForecastOperator",
    "SupervisedMLOperator",
    "ClusteringOperator",
    "CategoricalOutcomeAssociationOperator",
    "StatisticalTestOperator",
    "PCADimensionalityReductionOperator",
    "FeatureExplainabilityOperator",
    "AutocorrelationOperator",
    "DataCleaningOperator",
    "FeatureTransformationOperator",
    "GeneralEDAOperator",
    "ClarificationOperator",
    "TimeSeriesDecompositionOperator",
    "GovernedSQLOperator",
    "TypedOperatorRegistry",
    "_register_industry_ds_operators",
]
