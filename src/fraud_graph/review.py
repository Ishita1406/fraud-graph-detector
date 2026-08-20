from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from fraud_graph import config


class ReviewState(str, Enum):
    """The human-review workflow's own state axis -- distinct from the ML
    `risk_category` bands (LOW/MEDIUM/HIGH/CRITICAL) used since the real-time
    scoring phase. LOW_RISK/MEDIUM_RISK/HIGH_RISK come from `route_transaction`
    (configurable via LOW_RISK_THRESHOLD/HIGH_RISK_THRESHOLD); HIGH_RISK cases
    auto-advance to HUMAN_REVIEW, which only a human reviewer can move to
    APPROVED or REJECTED (see review_store.ReviewStore.submit_decision)."""

    LOW_RISK = "LOW_RISK"
    MEDIUM_RISK = "MEDIUM_RISK"
    HIGH_RISK = "HIGH_RISK"
    HUMAN_REVIEW = "HUMAN_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


DECISION_STATES = (ReviewState.APPROVED, ReviewState.REJECTED)


def route_transaction(
    fraud_probability: float,
    low_risk_threshold: float | None = None,
    high_risk_threshold: float | None = None,
) -> ReviewState:
    """Classify a transaction's initial risk state from its ML fraud probability.

    Thresholds default to config.LOW_RISK_THRESHOLD / config.HIGH_RISK_THRESHOLD
    (LOW_RISK_THRESHOLD / HIGH_RISK_THRESHOLD in .env) but can be overridden per
    call -- e.g. for tests, or callers that want a different policy without
    touching the environment.
    """
    low = config.LOW_RISK_THRESHOLD if low_risk_threshold is None else low_risk_threshold
    high = config.HIGH_RISK_THRESHOLD if high_risk_threshold is None else high_risk_threshold
    if low >= high:
        raise ValueError(f"LOW_RISK_THRESHOLD ({low}) must be less than HIGH_RISK_THRESHOLD ({high})")

    if fraud_probability >= high:
        return ReviewState.HIGH_RISK
    if fraud_probability < low:
        return ReviewState.LOW_RISK
    return ReviewState.MEDIUM_RISK


@dataclass
class Case:
    """A human-review case. Everything a reviewer needs is here: the transaction,
    the ML risk score, graph signals, ML signals, the LLM investigation
    explanation (if one ran), and the structured evidence bundle it was built
    from -- plus the review lifecycle fields (state, reviewer, decision, timestamps)
    that make the decision flow auditable.
    """

    case_id: str
    transaction: dict
    fraud_probability: float
    risk_category: str
    graph_signals: dict
    model_signals: dict
    evidence: dict | None
    investigation: dict | None
    investigation_error: str | None
    state: ReviewState
    created_at: str
    updated_at: str
    reviewer_id: str | None = None
    decision_notes: str | None = None
    decided_at: str | None = None


def new_case(
    transaction: dict,
    fraud_probability: float,
    risk_category: str,
    graph_signals: dict,
    model_signals: dict,
    evidence: dict | None = None,
    investigation: dict | None = None,
    investigation_error: str | None = None,
) -> Case:
    """Build a Case in its freshly-routed state (LOW_RISK/MEDIUM_RISK/HIGH_RISK) --
    not yet persisted, and not yet auto-advanced into HUMAN_REVIEW. That
    transition (and its audit log entry) is `ReviewStore.create_case`'s job,
    so the audit trail records both steps: how it was routed, and that routing
    is what put it in the queue.
    """
    now = datetime.now(timezone.utc).isoformat()
    state = route_transaction(fraud_probability)
    return Case(
        case_id=transaction["transaction_id"],
        transaction=transaction,
        fraud_probability=fraud_probability,
        risk_category=risk_category,
        graph_signals=graph_signals,
        model_signals=model_signals,
        evidence=evidence,
        investigation=investigation,
        investigation_error=investigation_error,
        state=state,
        created_at=now,
        updated_at=now,
    )
