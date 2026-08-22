from __future__ import annotations

from fraud_graph.review import ReviewState
from fraud_graph.review_store import ReviewStore

DEFAULT_ALERT_STATE = ReviewState.HUMAN_REVIEW


def list_alerts(store: ReviewStore, state: ReviewState = DEFAULT_ALERT_STATE) -> list[dict]:
    cases = store.list_cases(state)
    return [
        {
            "case_id": case.case_id,
            "transaction_id": case.transaction.get("transaction_id", case.case_id),
            "fraud_probability": case.fraud_probability,
            "risk_category": case.risk_category,
            "state": case.state.value,
            "amount": float(case.transaction.get("amount", 0.0)),
            "created_at": case.created_at,
        }
        for case in cases
    ]
