from __future__ import annotations

from fastapi import APIRouter, Depends

from fraud_graph.api import dependencies as deps
from fraud_graph.api import schemas
from fraud_graph.api.services import investigation_service
from fraud_graph.schema import validate_transaction

router = APIRouter(prefix="/investigations", tags=["investigations"])


@router.post("", response_model=schemas.InvestigationResponse)
def create_investigation(
    payload: schemas.TransactionIn,
    model=Depends(deps.get_model),
    driver=Depends(deps.get_neo4j_driver),
) -> dict:
    transaction = validate_transaction(payload.model_dump())
    result = investigation_service.investigate_transaction_payload(transaction, model, driver)
    return result.model_dump()
