import json
import sys
from pathlib import Path

import groq
import httpx
import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config, investigation_agent as ia
from fraud_graph.investigation_agent import (
    Evidence,
    InvestigationReport,
    InvestigationUnavailable,
    build_evidence,
    investigate,
    investigate_transaction,
)
from fraud_graph.realtime_pipeline import PredictionRecord

_FAKE_REQUEST = httpx.Request("POST", "https://api.groq.test/v1/chat/completions")


def _fake_response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code, request=_FAKE_REQUEST)


def _evidence(**overrides) -> Evidence:
    base = dict(
        transaction_id="tx-1",
        fraud_probability=0.71,
        risk_category="HIGH",
        transaction_amount=181000.0,
        transaction_type="TRANSFER",
        transaction_velocity={"transactions_originated": 1, "window_steps": 24, "as_of_step": 700},
        graph_features={"orig_out_degree": 1, "dest_pagerank": 0.46},
        connected_accounts=["C1", "C2"],
        shared_devices=None,
        shared_ips=None,
        community_information={"orig_connected_component_size": 93},
        cycle_detection={"orig_in_detected_cycle": False, "dest_in_detected_cycle": False},
        relevant_model_features=[("orig_balance_delta", 3.5)],
        unavailable_fields=["shared_devices", "shared_ips"],
    )
    base.update(overrides)
    return Evidence(**base)


def _prediction(**overrides) -> PredictionRecord:
    base = dict(
        transaction_id="tx-1",
        fraud_probability=0.71,
        risk_category="HIGH",
        graph_signals={"orig_out_degree": 1, "dest_pagerank": 0.46},
        model_signals={"model_version": "xgb_fraud_model", "top_features": [("orig_balance_delta", 3.5)]},
        timestamp="2026-08-20T00:00:00+00:00",
    )
    base.update(overrides)
    return PredictionRecord(**base)


VALID_REPORT_JSON = json.dumps(
    {
        "investigation_summary": "Large transfer to a highly-connected account.",
        "suspicious_signals": ["High fraud probability", "Destination has high pagerank"],
        "supporting_evidence": ["fraud_probability=0.71", "dest_pagerank=0.46"],
        "reasoning": "The model's high probability is corroborated by graph centrality signals.",
        "limitations": ["shared_devices and shared_ips are unavailable"],
        "recommended_action": "MANUAL_REVIEW",
    }
)


# --- pure schema tests, no network ---


def test_evidence_schema_accepts_unavailable_fields() -> None:
    evidence = _evidence()
    assert evidence.shared_devices is None
    assert evidence.shared_ips is None
    assert "shared_devices" in evidence.unavailable_fields
    assert "shared_ips" in evidence.unavailable_fields


def test_investigation_report_rejects_unknown_action() -> None:
    payload = json.loads(VALID_REPORT_JSON)
    payload["recommended_action"] = "DENY_TRANSACTION"
    with pytest.raises(ValidationError):
        InvestigationReport.model_validate(payload)


def test_investigation_report_rejects_missing_field() -> None:
    payload = json.loads(VALID_REPORT_JSON)
    del payload["reasoning"]
    with pytest.raises(ValidationError):
        InvestigationReport.model_validate(payload)


def test_investigation_report_valid_payload_parses() -> None:
    report = InvestigationReport.model_validate(json.loads(VALID_REPORT_JSON))
    assert report.recommended_action == "MANUAL_REVIEW"
    assert len(report.suspicious_signals) == 2


# --- investigate_transaction: mocked Groq client, no network/key required ---


def test_missing_api_key_raises_without_calling_groq(monkeypatch) -> None:
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    calls = []
    monkeypatch.setattr(ia, "_call_groq", lambda *a, **k: calls.append(1) or VALID_REPORT_JSON)
    with pytest.raises(InvestigationUnavailable, match="not configured"):
        investigate_transaction(_evidence())
    assert calls == []


def test_successful_call_returns_validated_report(monkeypatch) -> None:
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(ia, "_call_groq", lambda evidence, model, timeout: VALID_REPORT_JSON)
    report = investigate_transaction(_evidence())
    assert isinstance(report, InvestigationReport)
    assert report.recommended_action == "MANUAL_REVIEW"


def test_invalid_json_raises_investigation_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(ia, "_call_groq", lambda evidence, model, timeout: "not json")
    with pytest.raises(InvestigationUnavailable, match="schema validation"):
        investigate_transaction(_evidence())


def test_valid_json_wrong_schema_raises_investigation_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(ia, "_call_groq", lambda evidence, model, timeout: json.dumps({"foo": "bar"}))
    with pytest.raises(InvestigationUnavailable, match="schema validation"):
        investigate_transaction(_evidence())


def test_authentication_error_does_not_retry(monkeypatch) -> None:
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake-key-for-test")
    calls = []

    def _raise(*a, **k):
        calls.append(1)
        raise groq.AuthenticationError("bad key", response=_fake_response(401), body=None)

    monkeypatch.setattr(ia, "_call_groq", _raise)
    with pytest.raises(InvestigationUnavailable, match="authentication"):
        investigate_transaction(_evidence())
    assert len(calls) == 1


def test_bad_request_error_does_not_retry(monkeypatch) -> None:
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake-key-for-test")
    calls = []

    def _raise(*a, **k):
        calls.append(1)
        raise groq.BadRequestError("bad request", response=_fake_response(400), body=None)

    monkeypatch.setattr(ia, "_call_groq", _raise)
    with pytest.raises(InvestigationUnavailable, match="rejected"):
        investigate_transaction(_evidence())
    assert len(calls) == 1


def test_transient_error_retries_then_succeeds(monkeypatch) -> None:
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(ia.time, "sleep", lambda *_: None)
    calls = []

    def _flaky(*a, **k):
        calls.append(1)
        if len(calls) < 3:
            raise groq.APITimeoutError(request=_FAKE_REQUEST)
        return VALID_REPORT_JSON

    monkeypatch.setattr(ia, "_call_groq", _flaky)
    report = investigate_transaction(_evidence(), max_retries=3)
    assert len(calls) == 3
    assert report.recommended_action == "MANUAL_REVIEW"


def test_transient_error_exhausts_retries_and_raises(monkeypatch) -> None:
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(ia.time, "sleep", lambda *_: None)
    calls = []

    def _always_fails(*a, **k):
        calls.append(1)
        raise groq.RateLimitError("rate limited", response=_fake_response(429), body=None)

    monkeypatch.setattr(ia, "_call_groq", _always_fails)
    with pytest.raises(InvestigationUnavailable, match="RateLimitError"):
        investigate_transaction(_evidence(), max_retries=3)
    assert len(calls) == 3


def test_no_fake_api_key_leaks_into_exception_message(monkeypatch) -> None:
    secret = "gsk_super_secret_do_not_leak_1234567890"
    monkeypatch.setattr(config, "GROQ_API_KEY", secret)

    def _raise(*a, **k):
        raise groq.AuthenticationError("bad key", response=_fake_response(401), body=None)

    monkeypatch.setattr(ia, "_call_groq", _raise)
    with pytest.raises(InvestigationUnavailable) as excinfo:
        investigate_transaction(_evidence())
    assert secret not in str(excinfo.value)


# --- investigate(): always returns the ML prediction, LLM failure never withholds it ---


def test_investigate_falls_back_to_ml_only_when_groq_unavailable(monkeypatch) -> None:
    prediction = _prediction()

    def _fake_build_evidence(transaction, prediction, driver):
        return _evidence()

    def _raise_unavailable(*a, **k):
        raise InvestigationUnavailable("Groq call failed: APITimeoutError")

    monkeypatch.setattr(ia, "build_evidence", _fake_build_evidence)
    monkeypatch.setattr(ia, "investigate_transaction", _raise_unavailable)

    result = investigate({"name_orig": "C1", "name_dest": "C2"}, prediction, driver=object())

    assert result.transaction_id == "tx-1"
    assert result.fraud_probability == 0.71
    assert result.risk_category == "HIGH"
    assert result.investigation is None
    assert result.investigation_error is not None


def test_investigate_falls_back_when_evidence_gathering_fails(monkeypatch) -> None:
    prediction = _prediction()

    def _raise(*a, **k):
        raise RuntimeError("neo4j unreachable")

    monkeypatch.setattr(ia, "build_evidence", _raise)

    result = investigate({"name_orig": "C1", "name_dest": "C2"}, prediction, driver=object())

    assert result.fraud_probability == 0.71
    assert result.risk_category == "HIGH"
    assert result.investigation is None
    assert "evidence gathering failed" in result.investigation_error


def test_investigate_succeeds_end_to_end_with_mocked_groq(monkeypatch) -> None:
    prediction = _prediction()
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(ia, "build_evidence", lambda transaction, prediction, driver: _evidence())
    monkeypatch.setattr(ia, "_call_groq", lambda evidence, model, timeout: VALID_REPORT_JSON)

    result = investigate({"name_orig": "C1", "name_dest": "C2"}, prediction, driver=object())

    assert result.investigation is not None
    assert result.investigation_error is None
    assert result.investigation.recommended_action == "MANUAL_REVIEW"


# --- live Groq required (skips cleanly if no key configured) ---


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


MODEL_PATH = config.PROJECT_ROOT / "models" / "xgb_fraud_model.json"


@pytest.mark.skipif(not config.GROQ_API_KEY, reason="GROQ_API_KEY not configured")
@pytest.mark.skipif(not _neo4j_reachable(), reason="Neo4j not reachable")
@pytest.mark.skipif(not MODEL_PATH.exists(), reason="trained model not present")
def test_live_investigation_never_invents_unavailable_fields() -> None:
    from fraud_graph.model import load_model
    from fraud_graph.neo4j_loader import get_driver
    from fraud_graph.realtime_pipeline import score_transaction

    model = load_model(MODEL_PATH)
    driver = get_driver()
    try:
        transaction = {
            "transaction_id": "test-live-investigation-1",
            "step": 700,
            "transaction_type": "TRANSFER",
            "amount": 181000.0,
            "name_orig": "C_LIVE_AGENT_TEST_ORIG",
            "old_balance_orig": 181000.0,
            "new_balance_orig": 0.0,
            "name_dest": "C716083600",
            "old_balance_dest": 0.0,
            "new_balance_dest": 181000.0,
            "is_flagged_fraud": 1,
        }
        prediction = score_transaction(transaction, model, driver)
        result = investigate(transaction, prediction, driver)
    finally:
        driver.close()

    assert result.fraud_probability == prediction.fraud_probability
    assert result.risk_category == prediction.risk_category
    if result.investigation is not None:
        report = result.investigation
        assert report.recommended_action in {"NO_ACTION", "MONITOR", "MANUAL_REVIEW", "ESCALATE_IMMEDIATELY"}
        combined_text = " ".join(
            [report.investigation_summary, report.reasoning] + report.suspicious_signals + report.limitations
        ).lower()
        assert "ip address" not in combined_text or "unavailable" in combined_text
        assert "device" not in combined_text or "unavailable" in combined_text
    else:
        assert result.investigation_error is not None
