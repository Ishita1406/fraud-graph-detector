from __future__ import annotations

from fraud_graph.review import Case, ReviewState
from fraud_graph.review_store import ReviewStore


def _case_to_dict(case: Case) -> dict:
    return {
        "case_id": case.case_id,
        "state": case.state.value,
        "transaction": case.transaction,
        "fraud_probability": case.fraud_probability,
        "risk_category": case.risk_category,
        "graph_signals": case.graph_signals,
        "model_signals": case.model_signals,
        "evidence": case.evidence,
        "investigation": case.investigation,
        "investigation_error": case.investigation_error,
        "created_at": case.created_at,
        "updated_at": case.updated_at,
        "reviewer_id": case.reviewer_id,
        "decision_notes": case.decision_notes,
        "decided_at": case.decided_at,
    }


def list_cases(store: ReviewStore, state: ReviewState | None = None) -> list[dict]:
    return [_case_to_dict(c) for c in store.list_cases(state)]


def get_case(store: ReviewStore, case_id: str) -> dict:
    case = store.get_case(case_id)
    if case is None:
        raise KeyError(f"no case with id {case_id!r}")
    return _case_to_dict(case)


def decide_case(store: ReviewStore, case_id: str, decision: str, reviewer_id: str, notes: str | None) -> dict:
    case = store.submit_decision(case_id, ReviewState[decision], reviewer_id=reviewer_id, notes=notes)
    return _case_to_dict(case)


def get_audit_log(store: ReviewStore, case_id: str) -> list[dict]:
    return store.get_audit_log(case_id)
