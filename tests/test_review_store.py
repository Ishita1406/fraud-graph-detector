import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph.review import ReviewState, new_case
from fraud_graph.review_store import ReviewStore


def _transaction(transaction_id: str = "tx-1", **overrides) -> dict:
    base = {
        "transaction_id": transaction_id,
        "step": 10,
        "transaction_type": "TRANSFER",
        "amount": 181000.0,
        "name_orig": "C1",
        "name_dest": "C2",
    }
    base.update(overrides)
    return base


def _high_risk_case(transaction_id: str = "tx-1", **overrides) -> "Case":  # noqa: F821
    kwargs = dict(
        fraud_probability=0.9,
        risk_category="HIGH",
        graph_signals={"orig_out_degree": 1, "dest_pagerank": 0.46},
        model_signals={"model_version": "xgb_fraud_model", "top_features": [("orig_balance_delta", 3.5)]},
        evidence={"connected_accounts": ["C9"], "unavailable_fields": ["shared_devices", "shared_ips"]},
        investigation={
            "investigation_summary": "...",
            "suspicious_signals": ["..."],
            "supporting_evidence": ["..."],
            "reasoning": "...",
            "limitations": ["..."],
            "recommended_action": "MANUAL_REVIEW",
        },
        investigation_error=None,
    )
    kwargs.update(overrides)
    return new_case(_transaction(transaction_id), **kwargs)


def _low_risk_case(transaction_id: str = "tx-low") -> "Case":  # noqa: F821
    return new_case(
        _transaction(transaction_id, amount=50.0),
        fraud_probability=0.01,
        risk_category="LOW",
        graph_signals={},
        model_signals={},
    )


@pytest.fixture
def store(tmp_path):
    s = ReviewStore(db_path=tmp_path / "review_store_test.sqlite3")
    yield s
    s.close()


# --- create_case: routing + auto-advance + audit trail ---


def test_high_risk_case_auto_advances_to_human_review(store) -> None:
    case = store.create_case(_high_risk_case())
    assert case.state == ReviewState.HUMAN_REVIEW

    fetched = store.get_case("tx-1")
    assert fetched.state == ReviewState.HUMAN_REVIEW


def test_high_risk_case_audit_log_has_both_transitions(store) -> None:
    store.create_case(_high_risk_case())
    entries = store.get_audit_log("tx-1")
    assert len(entries) == 2
    assert entries[0]["from_state"] is None
    assert entries[0]["to_state"] == "HIGH_RISK"
    assert entries[0]["actor"] == "system"
    assert entries[1]["from_state"] == "HIGH_RISK"
    assert entries[1]["to_state"] == "HUMAN_REVIEW"
    assert entries[1]["actor"] == "system"


def test_low_risk_case_stays_low_risk_with_single_audit_entry(store) -> None:
    case = store.create_case(_low_risk_case())
    assert case.state == ReviewState.LOW_RISK
    entries = store.get_audit_log("tx-low")
    assert len(entries) == 1
    assert entries[0]["to_state"] == "LOW_RISK"


def test_get_case_returns_none_for_unknown_id(store) -> None:
    assert store.get_case("does-not-exist") is None


def test_list_cases_filters_by_state(store) -> None:
    store.create_case(_high_risk_case("tx-a"))
    store.create_case(_low_risk_case("tx-b"))

    pending = store.list_cases(ReviewState.HUMAN_REVIEW)
    assert [c.case_id for c in pending] == ["tx-a"]

    low = store.list_cases(ReviewState.LOW_RISK)
    assert [c.case_id for c in low] == ["tx-b"]

    all_cases = store.list_cases()
    assert {c.case_id for c in all_cases} == {"tx-a", "tx-b"}


def test_case_carries_reviewer_facing_fields(store) -> None:
    store.create_case(_high_risk_case())
    case = store.get_case("tx-1")
    assert case.transaction["amount"] == 181000.0
    assert case.fraud_probability == 0.9
    assert case.risk_category == "HIGH"
    assert case.graph_signals["dest_pagerank"] == 0.46
    assert case.model_signals["model_version"] == "xgb_fraud_model"
    assert case.evidence["connected_accounts"] == ["C9"]
    assert case.investigation["recommended_action"] == "MANUAL_REVIEW"


# --- submit_decision: the only path to APPROVED/REJECTED ---


def test_approve_transitions_human_review_to_approved(store) -> None:
    store.create_case(_high_risk_case())
    case = store.submit_decision("tx-1", ReviewState.APPROVED, reviewer_id="alice", notes="looks legitimate")

    assert case.state == ReviewState.APPROVED
    assert case.reviewer_id == "alice"
    assert case.decision_notes == "looks legitimate"
    assert case.decided_at is not None

    fetched = store.get_case("tx-1")
    assert fetched.state == ReviewState.APPROVED
    assert fetched.reviewer_id == "alice"


def test_reject_transitions_human_review_to_rejected(store) -> None:
    store.create_case(_high_risk_case())
    case = store.submit_decision("tx-1", ReviewState.REJECTED, reviewer_id="bob")
    assert case.state == ReviewState.REJECTED
    assert case.reviewer_id == "bob"


def test_decision_recorded_in_audit_log(store) -> None:
    store.create_case(_high_risk_case())
    store.submit_decision("tx-1", ReviewState.APPROVED, reviewer_id="alice", notes="ok")
    entries = store.get_audit_log("tx-1")
    assert len(entries) == 3
    assert entries[2]["from_state"] == "HUMAN_REVIEW"
    assert entries[2]["to_state"] == "APPROVED"
    assert entries[2]["actor"] == "alice"
    assert entries[2]["notes"] == "ok"


def test_cannot_decide_a_case_not_in_human_review(store) -> None:
    store.create_case(_low_risk_case())
    with pytest.raises(ValueError, match="not HUMAN_REVIEW"):
        store.submit_decision("tx-low", ReviewState.APPROVED, reviewer_id="alice")


def test_cannot_decide_twice(store) -> None:
    store.create_case(_high_risk_case())
    store.submit_decision("tx-1", ReviewState.APPROVED, reviewer_id="alice")
    with pytest.raises(ValueError, match="not HUMAN_REVIEW"):
        store.submit_decision("tx-1", ReviewState.REJECTED, reviewer_id="bob")


def test_cannot_decide_unknown_case(store) -> None:
    with pytest.raises(KeyError):
        store.submit_decision("does-not-exist", ReviewState.APPROVED, reviewer_id="alice")


def test_reviewer_id_is_required(store) -> None:
    store.create_case(_high_risk_case())
    with pytest.raises(ValueError, match="reviewer_id"):
        store.submit_decision("tx-1", ReviewState.APPROVED, reviewer_id="")


def test_reviewer_id_whitespace_only_is_rejected(store) -> None:
    store.create_case(_high_risk_case())
    with pytest.raises(ValueError, match="reviewer_id"):
        store.submit_decision("tx-1", ReviewState.APPROVED, reviewer_id="   ")


def test_decision_must_be_approved_or_rejected(store) -> None:
    store.create_case(_high_risk_case())
    with pytest.raises(ValueError, match="APPROVED"):
        store.submit_decision("tx-1", ReviewState.LOW_RISK, reviewer_id="alice")


def test_llm_investigation_alone_never_changes_case_state(store) -> None:
    """The investigation report is stored for a reviewer to read, but nothing in
    this module ever reads `recommended_action` to drive a state transition --
    only submit_decision (which requires a human reviewer_id) can."""
    case = store.create_case(_high_risk_case())
    assert case.investigation["recommended_action"] == "MANUAL_REVIEW"
    assert case.state == ReviewState.HUMAN_REVIEW  # unaffected by the LLM's recommendation


# --- durability across a reopened store ---


def test_decision_persists_across_reopened_store(tmp_path) -> None:
    db_path = tmp_path / "durable.sqlite3"
    store1 = ReviewStore(db_path=db_path)
    store1.create_case(_high_risk_case())
    store1.submit_decision("tx-1", ReviewState.REJECTED, reviewer_id="carol")
    store1.close()

    store2 = ReviewStore(db_path=db_path)
    try:
        case = store2.get_case("tx-1")
        assert case.state == ReviewState.REJECTED
        assert case.reviewer_id == "carol"
        assert len(store2.get_audit_log("tx-1")) == 3
    finally:
        store2.close()
