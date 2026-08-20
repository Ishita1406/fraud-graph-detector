import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config
from fraud_graph.features import FEATURE_COLUMNS
from fraud_graph.model import load_model
from fraud_graph.realtime_pipeline import build_feature_row, extract_graph_signals, score_transaction

MODEL_PATH = config.PROJECT_ROOT / "models" / "xgb_fraud_model.json"

_FAKE_GRAPH_SIGNALS = {
    f"{prefix}_{name}": 0
    for prefix in ("orig", "dest")
    for name in (
        "out_degree",
        "in_degree",
        "degree",
        "component_size",
        "degree_centrality",
        "pagerank",
        "distance_to_fraud",
        "suspicious_neighbor_count",
        "cycle_indicator",
    )
}


def _transaction(**overrides) -> dict:
    base = {
        "transaction_id": str(uuid.uuid4()),
        "step": 10,
        "transaction_type": "TRANSFER",
        "amount": 500.0,
        "name_orig": "C1000000000",
        "old_balance_orig": 500.0,
        "new_balance_orig": 0.0,
        "name_dest": "C2000000000",
        "old_balance_dest": 0.0,
        "new_balance_dest": 500.0,
        "is_flagged_fraud": 0,
    }
    base.update(overrides)
    return base


def _neo4j_reachable() -> bool:
    from fraud_graph.neo4j_loader import get_driver

    driver = get_driver()
    try:
        driver.verify_connectivity()
        return True
    except Exception:
        return False
    finally:
        driver.close()


# --- pure, no infra required ---


def test_build_feature_row_uses_injected_graph_signals() -> None:
    X = build_feature_row(_transaction(), _FAKE_GRAPH_SIGNALS)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == 1
    assert X["orig_pagerank"].iloc[0] == 0
    assert str(X["transaction_type"].dtype) == "category"


def test_build_feature_row_derives_transaction_features() -> None:
    X = build_feature_row(_transaction(amount=500.0, old_balance_orig=500.0, new_balance_orig=0.0), _FAKE_GRAPH_SIGNALS)
    assert X["orig_new_balance_zero"].iloc[0] == 1
    assert X["orig_balance_delta"].iloc[0] == 500.0


# --- live Neo4j required (skips cleanly if unreachable) ---

pytestmark_neo4j = pytest.mark.skipif(not _neo4j_reachable(), reason="Neo4j not reachable")


@pytestmark_neo4j
def test_extract_graph_signals_returns_all_expected_keys() -> None:
    from fraud_graph.neo4j_loader import get_driver

    driver = get_driver()
    try:
        signals = extract_graph_signals(driver, _transaction())
    finally:
        driver.close()
    assert set(signals.keys()) == set(_FAKE_GRAPH_SIGNALS.keys())


@pytestmark_neo4j
def test_extract_graph_signals_handles_brand_new_accounts() -> None:
    from fraud_graph.neo4j_loader import get_driver

    driver = get_driver()
    try:
        transaction = _transaction(
            transaction_id=str(uuid.uuid4()),
            name_orig=f"C{uuid.uuid4().int % 10**10}",
            name_dest=f"C{uuid.uuid4().int % 10**10}",
        )
        signals = extract_graph_signals(driver, transaction)
    finally:
        driver.close()
    assert signals["orig_degree"] == 0
    assert signals["orig_distance_to_fraud"] == -1
    assert signals["orig_component_size"] == 1


@pytestmark_neo4j
@pytest.mark.skipif(not MODEL_PATH.exists(), reason="trained model not present")
def test_score_transaction_returns_structured_prediction() -> None:
    from fraud_graph.neo4j_loader import get_driver

    model = load_model(MODEL_PATH)
    driver = get_driver()
    try:
        transaction = _transaction(transaction_id=str(uuid.uuid4()))
        prediction = score_transaction(transaction, model, driver)
    finally:
        driver.close()

    assert prediction.transaction_id == transaction["transaction_id"]
    assert 0.0 <= prediction.fraud_probability <= 1.0
    assert prediction.risk_category in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert set(prediction.graph_signals.keys()) == set(_FAKE_GRAPH_SIGNALS.keys())
    assert "top_features" in prediction.model_signals
    assert "model_version" in prediction.model_signals

    payload = prediction.to_dict()
    assert set(payload.keys()) == {
        "transaction_id",
        "fraud_probability",
        "risk_category",
        "graph_signals",
        "model_signals",
        "timestamp",
    }


@pytestmark_neo4j
@pytest.mark.skipif(not MODEL_PATH.exists(), reason="trained model not present")
def test_score_transaction_fraud_like_scores_higher_than_legit_like() -> None:
    from fraud_graph.neo4j_loader import get_driver

    model = load_model(MODEL_PATH)
    driver = get_driver()
    try:
        fraud_like = _transaction(
            transaction_id=str(uuid.uuid4()),
            transaction_type="TRANSFER",
            amount=250_000.0,
            name_orig=f"C{uuid.uuid4().int % 10**10}",
            old_balance_orig=250_000.0,
            new_balance_orig=0.0,
            name_dest=f"C{uuid.uuid4().int % 10**10}",
            old_balance_dest=0.0,
            new_balance_dest=250_000.0,
            is_flagged_fraud=1,
        )
        legit_like = _transaction(
            transaction_id=str(uuid.uuid4()),
            transaction_type="PAYMENT",
            amount=50.0,
            name_orig=f"C{uuid.uuid4().int % 10**10}",
            old_balance_orig=5000.0,
            new_balance_orig=4950.0,
            name_dest=f"M{uuid.uuid4().int % 10**10}",
            old_balance_dest=0.0,
            new_balance_dest=0.0,
            is_flagged_fraud=0,
        )
        fraud_result = score_transaction(fraud_like, model, driver)
        legit_result = score_transaction(legit_like, model, driver)
    finally:
        driver.close()

    assert fraud_result.fraud_probability > legit_result.fraud_probability
    assert legit_result.risk_category == "LOW"
