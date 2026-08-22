import pytest

from fraud_graph import investigation_agent, realtime_pipeline
from fraud_graph.api import dependencies as deps
from fraud_graph.investigation_agent import Evidence
from fraud_graph.realtime_pipeline import PredictionRecord
from fraud_graph.review_store import ReviewStore

from conftest import make_transaction


def _fake_prediction(transaction_id: str = "tx-1", probability: float = 0.02) -> PredictionRecord:
    return PredictionRecord(
        transaction_id=transaction_id,
        fraud_probability=probability,
        risk_category="HIGH" if probability >= 0.5 else "LOW",
        graph_signals={"orig_out_degree": 1},
        model_signals={
            "model_version": "test",
            "risk_bands": {"HIGH": 0.5},
            "top_features": [("amount", 0.1)],
        },
        timestamp="2026-08-22T00:00:00+00:00",
    )


def _fake_evidence(transaction: dict, prediction: PredictionRecord) -> Evidence:
    return Evidence(
        transaction_id=prediction.transaction_id,
        fraud_probability=prediction.fraud_probability,
        risk_category=prediction.risk_category,
        transaction_amount=float(transaction["amount"]),
        transaction_type=transaction["transaction_type"],
        transaction_velocity={"transactions_originated": 0, "window_steps": 24, "as_of_step": transaction["step"]},
        graph_features=prediction.graph_signals,
        connected_accounts=[],
        community_information={},
        cycle_detection={},
        relevant_model_features=[],
    )


@pytest.fixture
def review_store(tmp_path):
    store = ReviewStore(tmp_path / "review.sqlite3")
    yield store
    store.close()


def _wire(api_app, review_store) -> None:
    api_app.dependency_overrides[deps.get_model] = lambda: object()
    api_app.dependency_overrides[deps.get_neo4j_driver] = lambda: object()
    api_app.dependency_overrides[deps.get_review_store] = lambda: review_store


def test_low_risk_prediction_is_not_reviewed(api_app, client, review_store, monkeypatch) -> None:
    monkeypatch.setattr(realtime_pipeline, "score_transaction", lambda *a, **k: _fake_prediction(probability=0.02))
    _wire(api_app, review_store)

    response = client.post("/predictions", json=make_transaction())
    assert response.status_code == 200
    body = response.json()
    assert body["risk_category"] == "LOW"
    assert body["review_state"] == "LOW_RISK"
    assert body["graph_evidence"] == {"orig_out_degree": 1}
    assert body["ml_evidence"]["top_features"] == [["amount", 0.1]]
    assert review_store.get_case("tx-1") is None


def test_high_risk_prediction_creates_review_case_with_evidence(api_app, client, review_store, monkeypatch) -> None:
    monkeypatch.setattr(realtime_pipeline, "score_transaction", lambda *a, **k: _fake_prediction(probability=0.9))
    monkeypatch.setattr(
        investigation_agent,
        "build_evidence",
        lambda transaction, prediction, driver: _fake_evidence(transaction, prediction),
    )
    _wire(api_app, review_store)

    response = client.post("/predictions", json=make_transaction())
    assert response.status_code == 200
    body = response.json()
    assert body["risk_category"] == "HIGH"
    assert body["review_state"] == "HUMAN_REVIEW"

    case = review_store.get_case("tx-1")
    assert case is not None
    assert case.evidence is not None
    assert case.evidence["connected_accounts"] == []


def test_high_risk_prediction_creates_case_even_if_evidence_build_fails(api_app, client, review_store, monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise RuntimeError("evidence backend down")

    monkeypatch.setattr(realtime_pipeline, "score_transaction", lambda *a, **k: _fake_prediction(probability=0.9))
    monkeypatch.setattr(investigation_agent, "build_evidence", _boom)
    _wire(api_app, review_store)

    response = client.post("/predictions", json=make_transaction())
    assert response.status_code == 200

    case = review_store.get_case("tx-1")
    assert case is not None
    assert case.evidence is None


def test_business_rule_violation_returns_422(api_app, client, review_store) -> None:
    _wire(api_app, review_store)
    response = client.post("/predictions", json=make_transaction(name_orig="C1", name_dest="C1"))
    assert response.status_code == 422


def test_malformed_transaction_type_returns_422(api_app, client, review_store) -> None:
    _wire(api_app, review_store)
    response = client.post("/predictions", json=make_transaction(transaction_type="NOT_A_TYPE"))
    assert response.status_code == 422


def test_unexpected_scoring_failure_returns_500(api_app, client, review_store, monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(realtime_pipeline, "score_transaction", _boom)
    _wire(api_app, review_store)

    response = client.post("/predictions", json=make_transaction())
    assert response.status_code == 500
    assert response.json()["detail"] == "internal server error"
