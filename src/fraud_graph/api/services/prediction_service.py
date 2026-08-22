from __future__ import annotations

import logging

import xgboost as xgb
from neo4j import Driver

from fraud_graph import investigation_agent, realtime_pipeline, review
from fraud_graph.realtime_pipeline import PredictionRecord
from fraud_graph.review import ReviewState
from fraud_graph.review_store import ReviewStore

logger = logging.getLogger(__name__)


def score_and_route(
    transaction: dict,
    model: xgb.XGBClassifier,
    driver: Driver,
    review_store: ReviewStore,
) -> tuple[PredictionRecord, ReviewState]:
    """Score a transaction and route it into the human-review workflow, mirroring
    scripts/run_realtime_pipeline.py's per-message handling: every transaction is
    classified, but only a HIGH_RISK one gets a persisted, auditable case."""
    prediction = realtime_pipeline.score_transaction(transaction, model, driver)
    review_state = review.route_transaction(prediction.fraud_probability)

    if review_state == ReviewState.HIGH_RISK:
        evidence = None
        try:
            evidence = investigation_agent.build_evidence(transaction, prediction, driver)
        except Exception:
            logger.exception("failed to build evidence for transaction_id=%s", prediction.transaction_id)

        case = review.new_case(
            transaction,
            prediction.fraud_probability,
            prediction.risk_category,
            prediction.graph_signals,
            prediction.model_signals,
            evidence=evidence.model_dump() if evidence is not None else None,
        )
        case = review_store.create_case(case)
        review_state = case.state

    return prediction, review_state
