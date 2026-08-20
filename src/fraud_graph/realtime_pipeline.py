from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import pandas as pd
import xgboost as xgb
from neo4j import Driver

from fraud_graph import live_graph
from fraud_graph.features import FEATURE_COLUMNS, add_transaction_features
from fraud_graph.predict import RISK_BANDS, risk_category

logger = logging.getLogger(__name__)

MODEL_VERSION = "xgb_fraud_model"


@dataclass
class PredictionRecord:
    transaction_id: str
    fraud_probability: float
    risk_category: str
    graph_signals: dict
    model_signals: dict
    timestamp: str

    def to_dict(self) -> dict:
        return asdict(self)


def extract_graph_signals(driver: Driver, transaction: dict) -> dict:

    signals: dict = {}
    for prefix, key in (("orig", "name_orig"), ("dest", "name_dest")):
        account_signals = live_graph.compute_account_graph_signals(driver, transaction[key])
        for name, value in account_signals.items():
            signals[f"{prefix}_{name}"] = value
    return signals


def build_feature_row(transaction: dict, graph_signals: dict) -> pd.DataFrame:

    row = pd.DataFrame([transaction])
    row = add_transaction_features(row)
    for name, value in graph_signals.items():
        row[name] = value
    X = row[FEATURE_COLUMNS].copy()
    X["transaction_type"] = X["transaction_type"].astype("category")
    return X


def score_transaction(
    transaction: dict,
    model: xgb.XGBClassifier,
    driver: Driver,
    top_n: int = 5,
    update_graph: bool = True,
) -> PredictionRecord:

    if update_graph:
        live_graph.ingest_transaction(driver, transaction)

    graph_signals = extract_graph_signals(driver, transaction)
    X = build_feature_row(transaction, graph_signals)

    proba = float(model.predict_proba(X)[0, 1])

    dmatrix = xgb.DMatrix(X, enable_categorical=True)
    contribs = model.get_booster().predict(dmatrix, pred_contribs=True)[0]
    contrib_pairs = sorted(zip(FEATURE_COLUMNS, contribs[:-1]), key=lambda p: abs(p[1]), reverse=True)

    model_signals = {
        "model_version": MODEL_VERSION,
        "risk_bands": {label: threshold for threshold, label in RISK_BANDS},
        "top_features": [(name, float(value)) for name, value in contrib_pairs[:top_n]],
    }

    return PredictionRecord(
        transaction_id=transaction["transaction_id"],
        fraud_probability=proba,
        risk_category=risk_category(proba),
        graph_signals=graph_signals,
        model_signals=model_signals,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
