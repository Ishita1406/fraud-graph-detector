from __future__ import annotations

from fastapi import APIRouter, Depends

from fraud_graph.api import dependencies as deps
from fraud_graph.api import schemas
from fraud_graph.api.services import prediction_service
from fraud_graph.schema import validate_transaction

router = APIRouter(prefix="/predictions", tags=["predictions"])


@router.post("", response_model=schemas.PredictionResponse)
def create_prediction(
    payload: schemas.TransactionIn,
    model=Depends(deps.get_model),
    driver=Depends(deps.get_neo4j_driver),
    review_store=Depends(deps.get_review_store),
) -> dict:
    transaction = validate_transaction(payload.model_dump())
    prediction, review_state = prediction_service.score_and_route(transaction, model, driver, review_store)
    return {
        "transaction_id": prediction.transaction_id,
        "fraud_probability": prediction.fraud_probability,
        "risk_category": prediction.risk_category,
        "review_state": review_state.value,
        "graph_evidence": prediction.graph_signals,
        "ml_evidence": prediction.model_signals,
        "timestamp": prediction.timestamp,
    }
