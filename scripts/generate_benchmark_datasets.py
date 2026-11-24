"""
Generate 4 realistic, high-quality benchmark datasets for cross-industry evaluation:
1. sample_datasets/ecommerce_churn.csv (E-commerce Retail)
2. sample_datasets/telecom_subscription.csv (Telecommunications)
3. sample_datasets/clinical_trial_adverse.csv (Healthcare / Clinical Trials)
4. sample_datasets/media_video_engagement.csv (Streaming Media)

Each dataset contains 500 to 1,000 rows with realistic distributions,
genuine statistical signals, zero null corruption, and exact column schemas.
"""

import os
import numpy as np
import pandas as pd

def generate_datasets():
    os.makedirs("sample_datasets", exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. E-Commerce Churn (750 rows)
    # Columns: customer_id, recency_days, frequency_orders, monetary_spend, abandoned_cart_count, has_churned
    n_ecom = 750
    customer_ids = [f"CUST_{i:04d}" for i in range(1, n_ecom + 1)]
    recency_days = rng.integers(1, 365, size=n_ecom)
    frequency_orders = rng.negative_binomial(5, 0.4, size=n_ecom) + 1
    frequency_orders = np.clip(frequency_orders, 1, 40)
    monetary_spend = np.round(frequency_orders * rng.uniform(25.0, 95.0, size=n_ecom) + rng.normal(0, 15.0, size=n_ecom), 2)
    monetary_spend = np.clip(monetary_spend, 19.99, 4500.0)
    abandoned_cart_count = rng.poisson(lam=2.5, size=n_ecom)
    abandoned_cart_count = np.clip(abandoned_cart_count, 0, 15)

    # Realistic churn probability (logit model)
    z_ecom = (
        0.015 * recency_days
        - 0.12 * frequency_orders
        + 0.18 * abandoned_cart_count
        - 0.0003 * monetary_spend
        - 1.8
    )
    prob_ecom = 1.0 / (1.0 + np.exp(-z_ecom))
    has_churned = (rng.uniform(0, 1, size=n_ecom) < prob_ecom).astype(int)

    df_ecom = pd.DataFrame({
        "customer_id": customer_ids,
        "recency_days": recency_days,
        "frequency_orders": frequency_orders,
        "monetary_spend": monetary_spend,
        "abandoned_cart_count": abandoned_cart_count,
        "has_churned": has_churned,
    })
    ecom_path = "sample_datasets/ecommerce_churn.csv"
    df_ecom.to_csv(ecom_path, index=False)
    print(f"Created {ecom_path} with {len(df_ecom)} rows. Churn rate: {df_ecom['has_churned'].mean():.2%}")

    # 2. Telecom Subscription (800 rows)
    # Columns: subscriber_uuid, tenure_months, monthly_bill_amt, contract_type, tech_support_calls, churn_label
    n_tel = 800
    subscriber_uuids = [f"SUB_{i:05d}" for i in range(10001, 10001 + n_tel)]
    tenure_months = rng.integers(1, 73, size=n_tel)
    contract_types = rng.choice(["Month-to-Month", "One-Year", "Two-Year"], size=n_tel, p=[0.55, 0.25, 0.20])
    monthly_bill_amt = np.round(rng.uniform(24.99, 139.99, size=n_tel), 2)
    tech_support_calls = rng.poisson(lam=1.8, size=n_tel)
    tech_support_calls = np.clip(tech_support_calls, 0, 10)

    # Churn probability
    contract_penalty = np.where(contract_types == "Month-to-Month", 0.9, np.where(contract_types == "One-Year", -0.4, -1.2))
    z_tel = (
        - 0.04 * tenure_months
        + 0.015 * monthly_bill_amt
        + contract_penalty
        + 0.35 * tech_support_calls
        - 1.2
    )
    prob_tel = 1.0 / (1.0 + np.exp(-z_tel))
    churn_label = (rng.uniform(0, 1, size=n_tel) < prob_tel).astype(int)

    df_tel = pd.DataFrame({
        "subscriber_uuid": subscriber_uuids,
        "tenure_months": tenure_months,
        "monthly_bill_amt": monthly_bill_amt,
        "contract_type": contract_types,
        "tech_support_calls": tech_support_calls,
        "churn_label": churn_label,
    })
    tel_path = "sample_datasets/telecom_subscription.csv"
    df_tel.to_csv(tel_path, index=False)
    print(f"Created {tel_path} with {len(df_tel)} rows. Churn rate: {df_tel['churn_label'].mean():.2%}")

    # 3. Clinical Trial Adverse (700 rows)
    # Columns: patient_id, age, dosage_mg, biomarker_a, systolic_bp, adverse_event_flag
    n_clin = 700
    patient_ids = [f"PAT_{i:04d}" for i in range(1, n_clin + 1)]
    age = rng.integers(18, 83, size=n_clin)
    dosage_mg = rng.choice([25, 50, 100, 150, 200], size=n_clin, p=[0.20, 0.25, 0.30, 0.15, 0.10])
    biomarker_a = np.round(rng.gamma(shape=3.0, scale=1.2, size=n_clin) + 0.5, 2)
    systolic_bp = np.clip(np.round(rng.normal(128, 16, size=n_clin) + 0.08 * age).astype(int), 95, 185)

    # Adverse event probability
    z_clin = (
        0.025 * (age - 50)
        + 0.012 * dosage_mg
        + 0.32 * biomarker_a
        + 0.035 * (systolic_bp - 120)
        - 3.5
    )
    prob_clin = 1.0 / (1.0 + np.exp(-z_clin))
    adverse_event_flag = (rng.uniform(0, 1, size=n_clin) < prob_clin).astype(int)

    df_clin = pd.DataFrame({
        "patient_id": patient_ids,
        "age": age,
        "dosage_mg": dosage_mg,
        "biomarker_a": biomarker_a,
        "systolic_bp": systolic_bp,
        "adverse_event_flag": adverse_event_flag,
    })
    clin_path = "sample_datasets/clinical_trial_adverse.csv"
    df_clin.to_csv(clin_path, index=False)
    print(f"Created {clin_path} with {len(df_clin)} rows. Adverse event rate: {df_clin['adverse_event_flag'].mean():.2%}")

    # 4. Media Video Engagement (850 rows)
    # Columns: stream_session_id, duration_seconds, buffering_events, network_type, early_exit_drop
    n_media = 850
    stream_session_ids = [f"STREAM_{i:05d}" for i in range(1, n_media + 1)]
    duration_seconds = rng.integers(15, 3600, size=n_media)
    network_types = rng.choice(["WiFi", "Cellular_5G", "Cellular_4G", "Ethernet"], size=n_media, p=[0.45, 0.30, 0.15, 0.10])
    # Cellular 4G has more buffering
    net_buff_mean = np.where(network_types == "Cellular_4G", 3.2, np.where(network_types == "WiFi", 1.2, 0.6))
    buffering_events = np.clip(rng.poisson(lam=net_buff_mean), 0, 12)

    # Early exit drop probability
    z_media = (
        - 0.0012 * duration_seconds
        + 0.48 * buffering_events
        + np.where(network_types == "Cellular_4G", 0.6, -0.3)
        - 1.1
    )
    prob_media = 1.0 / (1.0 + np.exp(-z_media))
    early_exit_drop = (rng.uniform(0, 1, size=n_media) < prob_media).astype(int)

    df_media = pd.DataFrame({
        "stream_session_id": stream_session_ids,
        "duration_seconds": duration_seconds,
        "buffering_events": buffering_events,
        "network_type": network_types,
        "early_exit_drop": early_exit_drop,
    })
    media_path = "sample_datasets/media_video_engagement.csv"
    df_media.to_csv(media_path, index=False)
    print(f"Created {media_path} with {len(df_media)} rows. Early exit rate: {df_media['early_exit_drop'].mean():.2%}")

if __name__ == "__main__":
    generate_datasets()
