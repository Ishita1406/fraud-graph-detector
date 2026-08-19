import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph.model import best_f1_threshold, evaluate_model, load_model, save_model, train_model


def _synthetic_dataset(n: int = 2000, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(int)
    # a feature strongly correlated with the label, plus noise features
    signal = y * 5 + rng.normal(0, 1, n)
    noise1 = rng.normal(0, 1, n)
    noise2 = rng.choice(["A", "B", "C"], n)
    X = pd.DataFrame({"signal": signal, "noise1": noise1, "transaction_type": noise2})
    X["transaction_type"] = X["transaction_type"].astype("category")
    return X, pd.Series(y)


@pytest.fixture(scope="module")
def fitted_model():
    X, y = _synthetic_dataset(seed=0)
    X_val, y_val = _synthetic_dataset(seed=1)
    model = train_model(X, y, X_val, y_val)
    return model, X_val, y_val


def test_train_model_produces_informative_probabilities(fitted_model) -> None:
    model, X_val, y_val = fitted_model
    proba = model.predict_proba(X_val)[:, 1]
    assert proba.min() >= 0.0
    assert proba.max() <= 1.0
    # a model trained on a real signal should separate classes better than chance
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(y_val, proba) > 0.7


def test_best_f1_threshold_is_within_valid_range(fitted_model) -> None:
    model, X_val, y_val = fitted_model
    proba = model.predict_proba(X_val)[:, 1]
    threshold = best_f1_threshold(y_val, proba)
    assert 0.0 <= threshold <= 1.0


def test_evaluate_model_returns_all_required_metrics(fitted_model) -> None:
    model, X_val, y_val = fitted_model
    proba = model.predict_proba(X_val)[:, 1]
    threshold = best_f1_threshold(y_val, proba)
    metrics = evaluate_model(model, X_val, y_val, threshold)

    for key in ("precision", "recall", "f1", "roc_auc", "pr_auc", "confusion_matrix"):
        assert key in metrics
    assert len(metrics["confusion_matrix"]) == 2
    assert len(metrics["confusion_matrix"][0]) == 2


def test_save_and_load_model_round_trip_preserves_predictions(fitted_model, tmp_path) -> None:
    model, X_val, _ = fitted_model
    before = model.predict_proba(X_val)[:, 1]

    path = tmp_path / "model.json"
    save_model(model, path)
    reloaded = load_model(path)
    after = reloaded.predict_proba(X_val)[:, 1]

    np.testing.assert_allclose(before, after, rtol=1e-5)
