from __future__ import annotations

from fastapi import APIRouter, Depends

from fraud_graph.api import dependencies as deps
from fraud_graph.api import schemas
from fraud_graph.api.services import transaction_service

router = APIRouter(prefix="/transactions", tags=["transactions"])


@router.get("/{transaction_id}", response_model=schemas.TransactionDetail)
def get_transaction(transaction_id: str, driver=Depends(deps.get_neo4j_driver)) -> dict:
    return transaction_service.get_transaction(driver, transaction_id)
