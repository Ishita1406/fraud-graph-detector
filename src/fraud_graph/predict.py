from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import xgboost as xgb

from fraud_graph.features import FEATURE_COLUMNS, add_transaction_features
from fraud_graph.graph_profile import GraphProfile

RISK_BANDS = (
    (0.8, "CRITICAL"),
    (0.5, "HIGH"),
    (0.1, "MEDIUM"),
)


def risk_category(probability: float) -> str:
    for threshold, label in RISK_BANDS:
        if probability >= threshold:
            return label
    return "LOW"


@dataclass
class PredictionResult:
    fraud_probability: float
    risk_category: str
    top_features: list[tuple[str, float]]


def predict_transaction(
    transaction: dict, model: xgb.XGBClassifier, profile: GraphProfile, top_n: int = 5
) -> PredictionResult:
    row = pd.DataFrame([transaction])
    row = add_transaction_features(row)

    for prefix, key in (("orig", "name_orig"), ("dest", "name_dest")):
        for name, value in profile.features_for(transaction[key]).items():
            row[f"{prefix}_{name}"] = value

    X = row[FEATURE_COLUMNS].copy()
    X["transaction_type"] = X["transaction_type"].astype("category")

    proba = float(model.predict_proba(X)[0, 1])

    dmatrix = xgb.DMatrix(X, enable_categorical=True)
    contribs = model.get_booster().predict(dmatrix, pred_contribs=True)[0]
    contrib_pairs = sorted(
        zip(FEATURE_COLUMNS, contribs[:-1]), key=lambda p: abs(p[1]), reverse=True
    )

    return PredictionResult(
        fraud_probability=proba,
        risk_category=risk_category(proba),
        top_features=[(name, float(value)) for name, value in contrib_pairs[:top_n]],
    )
