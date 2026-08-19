import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph.features import FEATURE_COLUMNS, build_feature_table
from fraud_graph.graph_profile import build_graph_profile
from fraud_graph.model import train_model
from fraud_graph.predict import predict_transaction, risk_category


def _synthetic_transactions(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    is_fraud = (rng.random(n) < 0.05).astype(int)
    amount = np.where(is_fraud, rng.uniform(5000, 20000, n), rng.uniform(10, 2000, n))
    old_balance_orig = np.where(is_fraud, amount, rng.uniform(1000, 10000, n))
    new_balance_orig = np.where(is_fraud, 0.0, old_balance_orig - amount / 2)
    return pd.DataFrame(
        {
            "name_orig": [f"C{i}" for i in range(n)],
            "name_dest": [f"C{i + n}" for i in range(n)],
            "step": rng.integers(1, 100, n),
            "amount": amount,
            "old_balance_orig": old_balance_orig,
            "new_balance_orig": new_balance_orig,
            "old_balance_dest": rng.uniform(0, 5000, n),
            "new_balance_dest": rng.uniform(0, 5000, n),
            "transaction_type": np.where(is_fraud, "TRANSFER", "PAYMENT"),
            "is_fraud": is_fraud,
            "is_flagged_fraud": 0,
        }
    )


@pytest.fixture(scope="module")
def model_and_profile():
    train = _synthetic_transactions(seed=0)
    val = _synthetic_transactions(seed=1)
    profile = build_graph_profile(train)
    X_train, y_train = build_feature_table(train, profile)
    X_val, y_val = build_feature_table(val, profile)
    model = train_model(X_train, y_train, X_val, y_val)
    return model, profile


def test_risk_category_bands() -> None:
    assert risk_category(0.9) == "CRITICAL"
    assert risk_category(0.6) == "HIGH"
    assert risk_category(0.2) == "MEDIUM"
    assert risk_category(0.01) == "LOW"


def test_predict_transaction_returns_valid_result(model_and_profile) -> None:
    model, profile = model_and_profile
    transaction = {
        "step": 10,
        "transaction_type": "TRANSFER",
        "amount": 9000.0,
        "name_orig": "C1",
        "old_balance_orig": 9000.0,
        "new_balance_orig": 0.0,
        "name_dest": "C501",
        "old_balance_dest": 0.0,
        "new_balance_dest": 9000.0,
    }
    result = predict_transaction(transaction, model, profile)

    assert 0.0 <= result.fraud_probability <= 1.0
    assert result.risk_category in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert len(result.top_features) == 5
    assert all(name in FEATURE_COLUMNS for name, _ in result.top_features)


def test_predict_transaction_handles_unseen_accounts(model_and_profile) -> None:
    model, profile = model_and_profile
    transaction = {
        "step": 10,
        "transaction_type": "PAYMENT",
        "amount": 100.0,
        "name_orig": "C_BRAND_NEW",
        "old_balance_orig": 1000.0,
        "new_balance_orig": 900.0,
        "name_dest": "M_BRAND_NEW",
        "old_balance_dest": 0.0,
        "new_balance_dest": 100.0,
    }
    result = predict_transaction(transaction, model, profile)
    assert 0.0 <= result.fraud_probability <= 1.0
