from __future__ import annotations

from fastapi import APIRouter, Depends, Response

from fraud_graph.api import dependencies as deps
from fraud_graph.api import schemas
from fraud_graph.api.services import health_service

router = APIRouter(tags=["health"])


@router.get("/health", response_model=schemas.HealthResponse)
def health(
    response: Response,
    model=Depends(deps.get_model),
    driver=Depends(deps.get_neo4j_driver),
    store=Depends(deps.get_review_store),
) -> dict:
    result = health_service.check_health(model, driver, store)
    if result["status"] != "ok":
        response.status_code = 503
    return result
