import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph.review import Case, ReviewState, new_case, route_transaction


def _transaction(**overrides) -> dict:
    base = {
        "transaction_id": "tx-1",
        "step": 10,
        "transaction_type": "TRANSFER",
        "amount": 500.0,
        "name_orig": "C1",
        "name_dest": "C2",
    }
    base.update(overrides)
    return base


# --- route_transaction: pure, no I/O ---


def test_below_low_threshold_is_low_risk() -> None:
    assert route_transaction(0.05, low_risk_threshold=0.1, high_risk_threshold=0.5) == ReviewState.LOW_RISK


def test_at_low_threshold_is_not_low_risk() -> None:
    # boundary: "< low" is LOW_RISK, so exactly at the threshold falls into MEDIUM_RISK
    assert route_transaction(0.1, low_risk_threshold=0.1, high_risk_threshold=0.5) == ReviewState.MEDIUM_RISK


def test_between_thresholds_is_medium_risk() -> None:
    assert route_transaction(0.3, low_risk_threshold=0.1, high_risk_threshold=0.5) == ReviewState.MEDIUM_RISK


def test_at_high_threshold_is_high_risk() -> None:
    assert route_transaction(0.5, low_risk_threshold=0.1, high_risk_threshold=0.5) == ReviewState.HIGH_RISK


def test_above_high_threshold_is_high_risk() -> None:
    assert route_transaction(0.99, low_risk_threshold=0.1, high_risk_threshold=0.5) == ReviewState.HIGH_RISK


def test_uses_config_defaults_when_not_overridden(monkeypatch) -> None:
    from fraud_graph import config

    monkeypatch.setattr(config, "LOW_RISK_THRESHOLD", 0.2)
    monkeypatch.setattr(config, "HIGH_RISK_THRESHOLD", 0.6)
    assert route_transaction(0.1) == ReviewState.LOW_RISK
    assert route_transaction(0.4) == ReviewState.MEDIUM_RISK
    assert route_transaction(0.9) == ReviewState.HIGH_RISK


def test_invalid_threshold_ordering_raises() -> None:
    with pytest.raises(ValueError, match="must be less than"):
        route_transaction(0.5, low_risk_threshold=0.6, high_risk_threshold=0.4)


def test_invalid_threshold_ordering_equal_raises() -> None:
    with pytest.raises(ValueError, match="must be less than"):
        route_transaction(0.5, low_risk_threshold=0.5, high_risk_threshold=0.5)


# --- new_case: pure, no I/O ---


def test_new_case_routes_and_is_not_yet_advanced_to_human_review() -> None:
    case = new_case(
        _transaction(),
        fraud_probability=0.9,
        risk_category="HIGH",
        graph_signals={"orig_out_degree": 1},
        model_signals={"top_features": []},
    )
    assert isinstance(case, Case)
    # new_case reports the raw routing decision (HIGH_RISK); the auto-advance
    # into HUMAN_REVIEW plus its audit entry is ReviewStore.create_case's job.
    assert case.state == ReviewState.HIGH_RISK
    assert case.case_id == "tx-1"
    assert case.reviewer_id is None
    assert case.decided_at is None


def test_new_case_low_risk_stays_low_risk() -> None:
    case = new_case(
        _transaction(transaction_id="tx-2"),
        fraud_probability=0.01,
        risk_category="LOW",
        graph_signals={},
        model_signals={},
    )
    assert case.state == ReviewState.LOW_RISK


def test_new_case_carries_evidence_and_investigation_through() -> None:
    case = new_case(
        _transaction(transaction_id="tx-3"),
        fraud_probability=0.9,
        risk_category="HIGH",
        graph_signals={"orig_out_degree": 1},
        model_signals={"top_features": []},
        evidence={"connected_accounts": ["C9"]},
        investigation={"recommended_action": "MANUAL_REVIEW"},
        investigation_error=None,
    )
    assert case.evidence == {"connected_accounts": ["C9"]}
    assert case.investigation == {"recommended_action": "MANUAL_REVIEW"}
