""" Real-Time Payment Fraud Detection & Cost-Sensitive Scoring Engine
Tech Stack: Scikit-Learn, LightGBM (with HistGradientBoosting fallback), FastAPI, Pydantic
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_LGBM = False



# 1. Domain Data Generator (Simulates Imbalanced Payment Telemetry)

def generate_payment_dataset(n_samples: int = 20000, fraud_rate: float = 0.018, seed: int = 42) -> pd.DataFrame:
    """Generate realistic payment transaction telemetry with non-linear fraud signals."""
    rng = np.random.default_rng(seed)
    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    def _make_block(count: int, is_fraud: bool) -> pd.DataFrame:
        if is_fraud:
            amount = rng.lognormal(mean=5.4, sigma=0.9, size=count)
            velocity_1h = rng.poisson(lam=4.8, size=count)
            velocity_24h = velocity_1h + rng.poisson(lam=7.5, size=count)
            geo_distance_km = rng.exponential(scale=450.0, size=count)
            device_age_days = rng.exponential(scale=12.0, size=count)
            ip_risk_score = rng.beta(a=5.0, b=2.0, size=count)
            night_tx = rng.binomial(1, 0.55, size=count)
            is_new_merchant = rng.binomial(1, 0.72, size=count)
        else:
            amount = rng.lognormal(mean=3.7, sigma=0.85, size=count)
            velocity_1h = rng.poisson(lam=0.9, size=count)
            velocity_24h = velocity_1h + rng.poisson(lam=2.1, size=count)
            geo_distance_km = rng.exponential(scale=25.0, size=count)
            device_age_days = rng.exponential(scale=180.0, size=count)
            ip_risk_score = rng.beta(a=1.5, b=6.0, size=count)
            night_tx = rng.binomial(1, 0.18, size=count)
            is_new_merchant = rng.binomial(1, 0.22, size=count)

        return pd.DataFrame({
            "amount": np.round(amount, 2),
            "velocity_1h": velocity_1h,
            "velocity_24h": velocity_24h,
            "geo_distance_km": np.round(geo_distance_km, 2),
            "device_age_days": np.round(device_age_days, 1),
            "ip_risk_score": np.round(ip_risk_score, 4),
            "night_tx": night_tx,
            "is_new_merchant": is_new_merchant,
            "is_fraud": int(is_fraud),
        })

    df = pd.concat([_make_block(n_legit, False), _make_block(n_fraud, True)], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)



# 2. Feature Engineering Pipeline

FEATURE_COLUMNS = [
    "amount",
    "log_amount",
    "velocity_1h",
    "velocity_24h",
    "velocity_ratio_1h_24h",
    "geo_distance_km",
    "device_age_days",
    "ip_risk_score",
    "night_tx",
    "is_new_merchant",
    "high_risk_interaction",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific velocity, log-scale, and interaction features."""
    out = df.copy()
    out["log_amount"] = np.log1p(out["amount"])
    out["velocity_ratio_1h_24h"] = out["velocity_1h"] / np.maximum(out["velocity_24h"], 1)
    out["high_risk_interaction"] = (
        out["ip_risk_score"] * np.log1p(out["geo_distance_km"]) * (1 + out["is_new_merchant"])
    )
    return out[FEATURE_COLUMNS]



# 3. Cost-Sensitive Threshold Optimizer & Trainer

@dataclass
class FraudModelBundle:
    model: object
    optimal_threshold: float
    pr_auc: float
    roc_auc: float
    f1: float
    expected_savings: float
    top_features: List[Tuple[str, float]]


def _build_classifier(scale_pos_weight: float):
    if HAS_LGBM:
        return LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            verbose=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=31,
        class_weight="balanced",
        random_state=42,
    )


def optimize_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    false_positive_cost: float = 8.0,
) -> Tuple[float, float]:
    """
    Maximize net dollar savings:
    - Catching fraud saves `amount`
    - Flagging a legitimate transaction costs `false_positive_cost` (manual review + friction)
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    best_thresh = 0.5
    best_savings = -np.inf

    for thresh in np.linspace(0.05, 0.95, 91):
        preds = (y_prob >= thresh).astype(int)
        tp_mask = (preds == 1) & (y_true == 1)
        fp_mask = (preds == 1) & (y_true == 0)
        savings = float(amounts[tp_mask].sum() - fp_mask.sum() * false_positive_cost)
        if savings > best_savings:
            best_savings = savings
            best_thresh = float(thresh)

    return best_thresh, best_savings


def train_fraud_pipeline(df: pd.DataFrame) -> FraudModelBundle:
    """Train with Stratified K-Fold CV and calibrate cost-sensitive decision threshold."""
    X = engineer_features(df)
    y = df["is_fraud"].values
    amounts = df["amount"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(df))
    neg_count = (y == 0).sum()
    pos_count = max((y == 1).sum(), 1)
    scale_pos_weight = float(neg_count / pos_count)

    final_model = None
    for train_idx, val_idx in skf.split(X, y):
        clf = _build_classifier(scale_pos_weight)
        clf.fit(X.iloc[train_idx], y[train_idx])
        oof_probs[val_idx] = clf.predict_proba(X.iloc[val_idx])[:, 1]
        final_model = clf

    pr_auc = float(average_precision_score(y, oof_probs))
    roc_auc = float(roc_auc_score(y, oof_probs))
    opt_thresh, savings = optimize_cost_threshold(y, oof_probs, amounts)
    f1 = float(f1_score(y, (oof_probs >= opt_thresh).astype(int)))

    # Retrain on full dataset for production serving
    prod_model = _build_classifier(scale_pos_weight)
    prod_model.fit(X, y)

    perm = permutation_importance(prod_model, X.iloc[:2000], y[:2000], n_repeats=3, random_state=42)
    feat_imp = sorted(zip(FEATURE_COLUMNS, perm.importances_mean), key=lambda x: x[1], reverse=True)

    return FraudModelBundle(
        model=prod_model,
        optimal_threshold=opt_thresh,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        f1=f1,
        expected_savings=savings,
        top_features=[(k, round(float(v), 4)) for k, v in feat_imp[:5]],
    )



# 4. FastAPI Real-Time Scoring Service

app = FastAPI(title="Real-Time Payment Fraud Scoring API", version="1.0.0")
MODEL_BUNDLE: FraudModelBundle | None = None


class TransactionRequest(BaseModel):
    amount: float = Field(..., gt=0)
    velocity_1h: int = Field(..., ge=0)
    velocity_24h: int = Field(..., ge=0)
    geo_distance_km: float = Field(..., ge=0)
    device_age_days: float = Field(..., ge=0)
    ip_risk_score: float = Field(..., ge=0, le=1)
    night_tx: int = Field(..., ge=0, le=1)
    is_new_merchant: int = Field(..., ge=0, le=1)


class FraudScoreResponse(BaseModel):
    fraud_probability: float
    decision: str
    threshold_used: float
    latency_ms: float
    risk_factors: List[str]


@app.post("/predict", response_model=FraudScoreResponse)
def score_transaction(tx: TransactionRequest) -> FraudScoreResponse:
    assert MODEL_BUNDLE is not None, "Model not initialized"
    t0 = time.perf_counter()
    row = pd.DataFrame([tx.model_dump()])
    feats = engineer_features(row)
    prob = float(MODEL_BUNDLE.model.predict_proba(feats)[0, 1])
    decision = "BLOCK_OR_CHALLENGE" if prob >= MODEL_BUNDLE.optimal_threshold else "APPROVE"
    latency = (time.perf_counter() - t0) * 1000.0

    factors = []
    if tx.ip_risk_score > 0.65:
        factors.append("high_ip_risk")
    if tx.geo_distance_km > 200:
        factors.append("anomalous_geo_distance")
    if tx.velocity_1h >= 3:
        factors.append("high_1h_velocity")
    if tx.device_age_days < 7:
        factors.append("new_device")

    return FraudScoreResponse(
        fraud_probability=round(prob, 4),
        decision=decision,
        threshold_used=round(MODEL_BUNDLE.optimal_threshold, 3),
        latency_ms=round(latency, 3),
        risk_factors=factors or ["normal_profile"],
    )


if __name__ == "__main__":
    print("[ML-01] Generating payment telemetry dataset...")
    df_payments = generate_payment_dataset(n_samples=20000, fraud_rate=0.018)
    print("[ML-01] Training cost-sensitive fraud model...")
    MODEL_BUNDLE = train_fraud_pipeline(df_payments)
    print(
        f"Results -> PR-AUC: {MODEL_BUNDLE.pr_auc:.4f} | ROC-AUC: {MODEL_BUNDLE.roc_auc:.4f} | "
        f"F1: {MODEL_BUNDLE.f1:.4f} | Optimal Threshold: {MODEL_BUNDLE.optimal_threshold:.2f} | "
        f"Net Savings: ${MODEL_BUNDLE.expected_savings:,.2f}"
    )
    print(f"Top Risk Drivers: {MODEL_BUNDLE.top_features}")

    sample_tx = TransactionRequest(
        amount=840.0, velocity_1h=5, velocity_24h=9, geo_distance_km=620.0,
        device_age_days=2.0, ip_risk_score=0.88, night_tx=1, is_new_merchant=1
    )
    print("Sample Inference:", score_transaction(sample_tx).model_dump())
