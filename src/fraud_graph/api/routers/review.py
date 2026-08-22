from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from fraud_graph.api import dependencies as deps
from fraud_graph.api import schemas
from fraud_graph.api.services import review_service
from fraud_graph.review import ReviewState

router = APIRouter(prefix="/review/cases", tags=["review"])


@router.get("", response_model=list[schemas.CaseOut])
def list_cases(state: ReviewState | None = Query(None), store=Depends(deps.get_review_store)) -> list[dict]:
    return review_service.list_cases(store, state)


@router.get("/{case_id}", response_model=schemas.CaseOut)
def get_case(case_id: str, store=Depends(deps.get_review_store)) -> dict:
    return review_service.get_case(store, case_id)


@router.post("/{case_id}/decision", response_model=schemas.CaseOut)
def decide_case(case_id: str, payload: schemas.DecisionRequest, store=Depends(deps.get_review_store)) -> dict:
    return review_service.decide_case(store, case_id, payload.decision, payload.reviewer_id, payload.notes)


@router.get("/{case_id}/audit", response_model=list[schemas.AuditEntryOut])
def get_audit(case_id: str, store=Depends(deps.get_review_store)) -> list[dict]:
    return review_service.get_audit_log(store, case_id)
