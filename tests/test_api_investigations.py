from fraud_graph import investigation_agent, realtime_pipeline
from fraud_graph.api import dependencies as deps
from fraud_graph.investigation_agent import InvestigationReport, InvestigationResult
from fraud_graph.realtime_pipeline import PredictionRecord

from conftest import make_transaction


def _fake_prediction() -> PredictionRecord:
    return PredictionRecord(
        transaction_id="tx-1",
        fraud_probability=0.9,
        risk_category="HIGH",
        graph_signals={},
        model_signals={"model_version": "test", "risk_bands": {}, "top_features": []},
        timestamp="2026-08-22T00:00:00+00:00",
    )


def _wire(api_app) -> None:
    api_app.dependency_overrides[deps.get_model] = lambda: object()
    api_app.dependency_overrides[deps.get_neo4j_driver] = lambda: object()


def test_investigation_returns_llm_report_on_success(api_app, client, monkeypatch) -> None:
    monkeypatch.setattr(realtime_pipeline, "score_transaction", lambda *a, **k: _fake_prediction())
    monkeypatch.setattr(
        investigation_agent,
        "investigate",
        lambda transaction, prediction, driver: InvestigationResult(
            transaction_id=prediction.transaction_id,
            fraud_probability=prediction.fraud_probability,
            risk_category=prediction.risk_category,
            investigation=InvestigationReport(
                investigation_summary="looks risky",
                suspicious_signals=["large amount"],
                supporting_evidence=["amount above typical"],
                reasoning="high amount transfer to a new account",
                limitations=["no device data"],
                recommended_action="MANUAL_REVIEW",
            ),
            investigation_error=None,
        ),
    )
    _wire(api_app)

    response = client.post("/investigations", json=make_transaction())
    assert response.status_code == 200
    body = response.json()
    assert body["investigation"]["recommended_action"] == "MANUAL_REVIEW"
    assert body["investigation_error"] is None
    assert body["fraud_probability"] == 0.9


def test_investigation_falls_back_to_ml_only_when_llm_unavailable(api_app, client, monkeypatch) -> None:
    monkeypatch.setattr(realtime_pipeline, "score_transaction", lambda *a, **k: _fake_prediction())
    monkeypatch.setattr(
        investigation_agent,
        "investigate",
        lambda transaction, prediction, driver: InvestigationResult(
            transaction_id=prediction.transaction_id,
            fraud_probability=prediction.fraud_probability,
            risk_category=prediction.risk_category,
            investigation=None,
            investigation_error="GROQ_API_KEY is not configured",
        ),
    )
    _wire(api_app)

    response = client.post("/investigations", json=make_transaction())
    assert response.status_code == 200
    body = response.json()
    assert body["investigation"] is None
    assert body["investigation_error"] == "GROQ_API_KEY is not configured"
