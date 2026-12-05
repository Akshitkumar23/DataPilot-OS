"""Adversarial contract: every algorithm advertised by the Copilot schema must train.

The TrainAutoMLArgs enum advertises algorithms; the engine must implement all of
them. A schema value with no estimator is a live dead end for the user.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import pytest

from backend.dataset_engine.ml_engine import ml_engine


def _df(rows: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=rows)
    x2 = rng.normal(size=rows)
    segment = np.where(rng.random(rows) > 0.5, "pro", "free")
    return pd.DataFrame({
        "x1": x1,
        "x2": x2,
        "segment": segment,
        "target_cls": (x1 + x2 + (segment == "pro") > 0.3).astype(int),
        "target_reg": x1 * 2.5 - x2 + rng.normal(scale=0.1, size=rows),
    })


ADVERTISED_CLASSIFICATION = ("random_forest", "gradient_boosting", "decision_tree", "logistic_regression")
ADVERTISED_REGRESSION = ("random_forest", "gradient_boosting", "decision_tree", "linear_regression", "ridge")


@pytest.mark.parametrize("algorithm", ADVERTISED_CLASSIFICATION)
def test_every_advertised_classification_algorithm_trains(algorithm):
    df = _df()
    res = ml_engine.train_model(
        df=df,
        target="target_cls",
        features=["x1", "x2", "segment"],
        task="classification",
        algorithm=algorithm,
        validation_strategy="split",
    )
    assert res["algorithm"], res
    assert res["metrics"]["primary_score"] is not None


@pytest.mark.parametrize("algorithm", ADVERTISED_REGRESSION)
def test_every_advertised_regression_algorithm_trains(algorithm):
    df = _df()
    res = ml_engine.train_model(
        df=df,
        target="target_reg",
        features=["x1", "x2", "segment"],
        task="regression",
        algorithm=algorithm,
        validation_strategy="split",
    )
    assert res["algorithm"], res
    assert res["metrics"]["primary_score"] is not None


def test_automl_tournament_includes_every_advertised_algorithm():
    df = _df()
    res = ml_engine.train_model(
        df=df,
        target="target_cls",
        features=["x1", "x2", "segment"],
        task="classification",
        algorithm="automl",
        validation_strategy="split",
    )
    seen = {row["algorithm_id"] for row in res.get("tournament") or []}
    assert set(ADVERTISED_CLASSIFICATION) <= seen, seen