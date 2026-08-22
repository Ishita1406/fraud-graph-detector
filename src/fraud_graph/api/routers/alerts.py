from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from fraud_graph.api import dependencies as deps
from fraud_graph.api import schemas
from fraud_graph.api.services import alert_service
from fraud_graph.review import ReviewState

router = APIRouter(prefix="/alerts", tags=["alerts"])


@router.get("", response_model=list[schemas.AlertOut])
def list_alerts(
    state: ReviewState = Query(ReviewState.HUMAN_REVIEW),
    store=Depends(deps.get_review_store),
) -> list[dict]:
    return alert_service.list_alerts(store, state=state)
