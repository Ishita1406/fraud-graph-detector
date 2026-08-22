from __future__ import annotations

import xgboost as xgb
from neo4j import Driver

from fraud_graph import investigation_agent, realtime_pipeline
from fraud_graph.investigation_agent import InvestigationResult


def investigate_transaction_payload(
    transaction: dict, model: xgb.XGBClassifier, driver: Driver
) -> InvestigationResult:
    """Score the transaction, then run the LLM investigation over it. Does not
    write the transaction into the live graph (update_graph=False) -- this
    endpoint is for ad hoc investigation and may be called independently of
    (or after) POST /predictions, so it must not risk ingesting the same
    transaction into Neo4j twice."""
    prediction = realtime_pipeline.score_transaction(transaction, model, driver, update_graph=False)
    return investigation_agent.investigate(transaction, prediction, driver)
