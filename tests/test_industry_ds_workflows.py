"""
Adversarial & Mathematical Invariant Tests for Industry DS Operators
===================================================================
Tests all 5 senior DS workflow operators in `backend.ds_engine.industry_ds_operators`:
1. SurvivalAnalysisOperator (Kaplan-Meier + Greenwood SE/CI + Log-Rank)
2. ABExperimentOperator (SRM gate, ITT user/cluster aggregation, guardrails, power + DEFF)
3. SimpsonParadoxAndConfounderOperator (stratification, sign-reversal detection, BH-FDR)
4. SessionizationOperator (UTC ordering, merge_intervals, unknown_exit, event reconciliation)
5. MissingnessDiagnosticOperator (MCAR vs MAR diagnosis + FDR + stratified imputation)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.ds_engine.typed_operators import TypedOperatorRegistry
from backend.ds_engine.intent_schema import AnalysisIntentV2


_TASK_FAMILY_MAP = {
    "survival_analysis": "statistical_test",
    "ab_experiment": "statistical_test",
    "simpson_paradox_check": "statistical_test",
    "sessionize_events": "event_window_analysis",
    "diagnose_missingness": "data_cleaning",
}


def _make_intent(tool_name: str, **arguments) -> AnalysisIntentV2:
    return AnalysisIntentV2(
        task_family=_TASK_FAMILY_MAP[tool_name],
        arguments=arguments,
    )


# ---------------------------------------------------------------------------
# 1. Registry & Survival Analysis (Kaplan-Meier + Log-Rank)
# ---------------------------------------------------------------------------

def test_industry_operators_registered_in_typed_registry():
    registry = TypedOperatorRegistry()
    for name in (
        "survival_analysis",
        "ab_experiment",
        "simpson_paradox_check",
        "sessionize_events",
        "diagnose_missingness",
    ):
        assert registry.get_operator(name) is not None, f"{name} missing from TypedOperatorRegistry"


def test_survival_analysis_kaplan_meier_and_log_rank():
    rng = np.random.default_rng(42)
    n_per_group = 60
    dur_fast = rng.exponential(scale=10.0, size=n_per_group) + 1.0
    ev_fast = rng.binomial(1, 0.85, size=n_per_group)
    dur_slow = rng.exponential(scale=45.0, size=n_per_group) + 1.0
    ev_slow = rng.binomial(1, 0.55, size=n_per_group)

    df = pd.DataFrame({
        "watch_seconds": np.concatenate([dur_fast, dur_slow]),
        "early_exit": np.concatenate([ev_fast, ev_slow]),
        "cohort": ["legacy"] * n_per_group + ["new_player"] * n_per_group,
    })

    op = TypedOperatorRegistry().get_operator("survival_analysis")
    out = op.execute(
        df,
        _make_intent(
            "survival_analysis",
            duration_col="watch_seconds",
            event_col="early_exit",
            group_col="cohort",
        ),
    )

    assert out.status == "SUCCEEDED", out.error_message
    data = out.data

    # KM curves must be monotonically non-increasing within [0, 1] with valid CIs
    records = data.get("records") or []
    assert records, f"Expected survival curve records in output data keys={list(data.keys())}"
    by_group = {}
    for pt in records:
        by_group.setdefault(pt["group"], []).append(pt)
    assert len(by_group) == 2
    for grp, pts in by_group.items():
        probs = [p["survival_prob"] for p in pts]
        assert all(0.0 <= s <= 1.0 for s in probs), f"Out of bounds survival in {grp}"
        assert probs == sorted(probs, reverse=True), f"KM curve not monotonic in {grp}"
        for p in pts:
            assert 0.0 <= p["ci_lower"] <= p["survival_prob"] <= p["ci_upper"] <= 1.0

    # Log-rank test must detect strong separation between scale=10 and scale=45
    log_rank = data.get("log_rank_test") or data.get("log_rank") or {}
    assert log_rank, f"Expected log-rank test result in {list(data.keys())}"
    assert log_rank["p_value"] < 0.01


def test_survival_analysis_rejects_non_positive_durations():
    df = pd.DataFrame({
        "duration": [0.0, -5.0, 10.0, 12.0],
        "event": [1, 0, 1, 0],
    })
    op = TypedOperatorRegistry().get_operator("survival_analysis")
    out = op.execute(
        df,
        _make_intent("survival_analysis", duration_col="duration", event_col="event"),
    )
    assert out.status == "FAILED"


# ---------------------------------------------------------------------------
# 2. A/B Experimentation (SRM Gate, ITT Cluster Aggregation, Power + DEFF)
# ---------------------------------------------------------------------------

def test_ab_experiment_detects_srm_and_blocks_rollout():
    # Severe 75/25 assignment imbalance against expected 50/50
    n_ctrl, n_trt = 750, 250
    df = pd.DataFrame({
        "variant": ["control"] * n_ctrl + ["treatment"] * n_trt,
        "converted": [0] * (n_ctrl - 75) + [1] * 75 + [0] * (n_trt - 100) + [1] * 100,
    })

    op = TypedOperatorRegistry().get_operator("ab_experiment")
    out = op.execute(
        df,
        _make_intent(
            "ab_experiment",
            action="analyze",
            variant_col="variant",
            outcome_col="converted",
            expected_ratio=0.5,
        ),
    )

    assert out.status == "SUCCEEDED"
    assert out.data.get("srm_failed") is True
    srm = out.data.get("srm_check") or {}
    assert srm.get("srm_failed") is True
    verdict = str(out.data.get("decision") or "").upper()
    assert "STOP" in verdict or "BLOCK" in verdict or "FAIL" in verdict or "INVALID" in verdict or "SRM" in verdict


def test_ab_experiment_cluster_aggregation_and_power_deff():
    rng = np.random.default_rng(7)
    # 100 users per arm, 5 repeated events per user -> 1000 rows, but N_users=200
    rows = []
    for arm, p in [("control", 0.20), ("treatment", 0.45)]:
        for u in range(100):
            uid = f"{arm}_{u}"
            conv = int(rng.random() < p)
            for _ in range(5):
                rows.append({"user_id": uid, "variant": arm, "converted": conv, "latency_ms": 120.0})
    df = pd.DataFrame(rows)

    op = TypedOperatorRegistry().get_operator("ab_experiment")
    out = op.execute(
        df,
        _make_intent(
            "ab_experiment",
            action="analyze",
            variant_col="variant",
            outcome_col="converted",
            user_col="user_id",
            guardrail_cols=["latency_ms"],
        ),
    )
    assert out.status == "SUCCEEDED", out.error_message
    primary = out.data.get("primary_effect") or {}
    assert primary["n_control"] == 100
    assert primary["n_treatment"] == 100
    assert primary["is_significant"] is True

    # Power + DEFF calculation: m=50, rho=0.05 -> DEFF = 1 + 49*0.05 = 3.45
    pwr = op.execute(
        pd.DataFrame(),
        _make_intent(
            "ab_experiment",
            action="power_sample_size",
            baseline=0.10,
            mde=0.02,
            alpha=0.05,
            power=0.80,
            cluster_size=50,
            icc=0.05,
        ),
    )
    assert pwr.status == "SUCCEEDED", pwr.error_message
    assert pwr.data["deff"] == pytest.approx(3.45, rel=1e-4)
    assert pwr.data["sample_size_per_arm"] >= pwr.data["sample_size_per_arm_unadjusted"] * 3.4


# ---------------------------------------------------------------------------
# 3. Simpson's Paradox & Confounder Stratification + BH-FDR
# ---------------------------------------------------------------------------

def test_simpson_paradox_detects_sign_reversal_across_strata():
    # Classic Simpson's paradox in group effect:
    # Stratum Easy: control=0.90 (n=10), treatment=0.95 (n=90) -> treatment +0.05
    # Stratum Hard: control=0.30 (n=90), treatment=0.40 (n=10) -> treatment +0.10
    # Aggregate:    control=0.36,         treatment=0.895 ... let's flip so aggregate is NEGATIVE while strata are POSITIVE:
    # Stratum Easy: control=0.80 (n=90), treatment=0.90 (n=10) -> +0.10
    # Stratum Hard: control=0.20 (n=10), treatment=0.35 (n=90) -> +0.15
    # Aggregate:    control=(72+2)/100=0.74, treatment=(9+31.5)/100=0.405 -> -0.335!
    rows = []
    rows += [{"difficulty": "easy", "group": "control", "success": 1}] * 72
    rows += [{"difficulty": "easy", "group": "control", "success": 0}] * 18
    rows += [{"difficulty": "easy", "group": "treatment", "success": 1}] * 9
    rows += [{"difficulty": "easy", "group": "treatment", "success": 0}] * 1
    rows += [{"difficulty": "hard", "group": "control", "success": 1}] * 2
    rows += [{"difficulty": "hard", "group": "control", "success": 0}] * 8
    rows += [{"difficulty": "hard", "group": "treatment", "success": 1}] * 32
    rows += [{"difficulty": "hard", "group": "treatment", "success": 0}] * 58
    df = pd.DataFrame(rows)

    op = TypedOperatorRegistry().get_operator("simpson_paradox_check")
    out = op.execute(
        df,
        _make_intent(
            "simpson_paradox_check",
            metric_col="success",
            group_col="group",
            confounder_cols=["difficulty"],
        ),
    )
    assert out.status == "SUCCEEDED", out.error_message
    assert out.data.get("simpson_paradox_detected") is True
    strata = out.data.get("strata") or out.data.get("records") or []
    assert len(strata) >= 2
    assert any("fdr" in str(k).lower() or "adjusted" in str(k).lower() for k in strata[0].keys())


# ---------------------------------------------------------------------------
# 4. Event Sessionization (merge_intervals, unknown_exit, reconciliation)
# ---------------------------------------------------------------------------

def test_sessionization_merges_intervals_and_tracks_unknown_exit():
    # Session 1 (u1): start -> seek/replay overlapping [0, 30] and [20, 50] -> unique span = 50s, complete
    # Session 2 (u2): start -> progress [0, 15], NO terminal event -> unknown_exit
    # Session 3 (u3): start -> progress [0, 20] -> exit -> early_exit
    df = pd.DataFrame([
        # Out-of-order intentional to verify UTC chronological sorting
        {"user": "u1", "ts": "2026-01-01T10:00:40Z", "ev": "heartbeat", "pos": 20.0, "pos_end": 50.0, "dur": 50.0},
        {"user": "u1", "ts": "2026-01-01T10:00:00Z", "ev": "play", "pos": 0.0, "pos_end": 30.0, "dur": 50.0},
        {"user": "u1", "ts": "2026-01-01T10:00:50Z", "ev": "complete", "pos": 50.0, "pos_end": 50.0, "dur": 50.0},
        {"user": "u2", "ts": "2026-01-01T11:00:00Z", "ev": "play", "pos": 0.0, "pos_end": 15.0, "dur": 100.0},
        {"user": "u3", "ts": "2026-01-01T12:00:00Z", "ev": "play", "pos": 0.0, "pos_end": 20.0, "dur": 100.0},
        {"user": "u3", "ts": "2026-01-01T12:00:25Z", "ev": "exit", "pos": 20.0, "pos_end": 20.0, "dur": 100.0},
    ])

    op = TypedOperatorRegistry().get_operator("sessionize_events")
    out = op.execute(
        df,
        _make_intent(
            "sessionize_events",
            entity_col="user",
            timestamp_col="ts",
            event_col="ev",
            position_col="pos",
            interval_end_col="pos_end",
            duration_col="dur",
        ),
    )
    assert out.status == "SUCCEEDED", out.error_message
    data = out.data

    reconcil = data.get("reconciliation") or data
    assert reconcil["input_events"] == 6
    assert reconcil["accounted_events"] + reconcil.get("orphan_events", 0) == 6

    sessions = out.dataframe
    assert len(sessions) == 3

    u1_row = sessions[sessions.apply(lambda r: r.get("entity_id", r.get("u", r.get("user"))) == "u1", axis=1)].iloc[0]
    # Overlapping [0, 30] and [20, 50] must merge to 50.0 (not 60.0!)
    assert float(u1_row["active_coverage_sec"]) == pytest.approx(50.0, abs=1e-6)

    outcomes = set(sessions["outcome"].astype(str).tolist())
    assert "completed" in outcomes
    assert "unknown_exit" in outcomes
    assert "early_exit" in outcomes


# ---------------------------------------------------------------------------
# 5. Missingness Diagnostic (MCAR vs MAR + Stratified Imputation)
# ---------------------------------------------------------------------------

def test_missingness_diagnostic_identifies_mar_and_imputes_preserving_indicators():
    rng = np.random.default_rng(123)
    n = 120
    device = np.array(["mobile"] * 60 + ["desktop"] * 60)
    # Strong MAR: mobile has ~75% missing latency, desktop has ~5% missing latency
    miss_mask = np.concatenate([rng.random(60) < 0.75, rng.random(60) < 0.05])
    latency = np.where(device == "mobile", rng.normal(250, 20, n), rng.normal(80, 10, n)).astype(float)
    latency[miss_mask] = np.nan
    # Pure MCAR noise column
    mcar_col = rng.normal(10, 2, n)
    mcar_col[rng.random(n) < 0.30] = np.nan

    df = pd.DataFrame({
        "device": device,
        "latency_ms": latency,
        "noise_metric": mcar_col,
    })

    op = TypedOperatorRegistry().get_operator("diagnose_missingness")
    out = op.execute(
        df,
        _make_intent(
            "diagnose_missingness",
            columns=["latency_ms", "noise_metric"],
            covariate_cols=["device"],
            action="diagnose_and_impute",
            impute_method="median",
            group_by_col="device",
            preserve_indicators=True,
        ),
    )

    assert out.status == "SUCCEEDED", out.error_message
    summaries = out.data.get("column_summaries") or {}
    lat_summary = summaries.get("latency_ms") or {}
    assert "MAR" in str(lat_summary.get("mechanism", "")).upper() or "INFORMATIVE" in str(lat_summary.get("mechanism", "")).upper()
    assoc_names = [a.get("covariate") if isinstance(a, dict) else a for a in (lat_summary.get("associated_covariates") or [])]
    assert "device" in assoc_names

    imputed_df = out.dataframe
    assert len(imputed_df) == len(df)
    assert imputed_df["latency_ms"].isna().sum() == 0
    assert "latency_ms_is_missing" in imputed_df.columns
    assert int(imputed_df["latency_ms_is_missing"].sum()) == int(df["latency_ms"].isna().sum())
