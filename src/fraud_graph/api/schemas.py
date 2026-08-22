from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TransactionIn(BaseModel):
    transaction_id: str
    step: int = Field(ge=1)
    transaction_type: Literal["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]
    amount: float = Field(ge=0)
    name_orig: str
    old_balance_orig: float = Field(ge=0)
    new_balance_orig: float = Field(ge=0)
    name_dest: str
    old_balance_dest: float = Field(ge=0)
    new_balance_dest: float = Field(ge=0)
    is_flagged_fraud: int = 0


class ModelEvidence(BaseModel):
    model_version: str
    risk_bands: dict[str, float]
    top_features: list[tuple[str, float]]


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    risk_category: str
    review_state: str
    graph_evidence: dict
    ml_evidence: ModelEvidence
    timestamp: str


class TransactionDetail(BaseModel):
    transaction_id: str
    from_account: str
    to_account: str
    transaction_type: str
    amount: float
    step: int
    is_flagged_fraud: bool
    ingested_at: str | None = None


class InvestigationReportOut(BaseModel):
    investigation_summary: str
    suspicious_signals: list[str]
    supporting_evidence: list[str]
    reasoning: str
    limitations: list[str]
    recommended_action: str


class InvestigationResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    risk_category: str
    investigation: InvestigationReportOut | None = None
    investigation_error: str | None = None


class GraphNeighborhoodResponse(BaseModel):
    account_id: str
    nodes: list[str]
    edges: list[dict]
    signals: dict


class AlertOut(BaseModel):
    case_id: str
    transaction_id: str
    fraud_probability: float
    risk_category: str
    state: str
    amount: float
    created_at: str


class CaseOut(BaseModel):
    case_id: str
    state: str
    transaction: dict
    fraud_probability: float
    risk_category: str
    graph_signals: dict
    model_signals: dict
    evidence: dict | None
    investigation: dict | None
    investigation_error: str | None
    created_at: str
    updated_at: str
    reviewer_id: str | None
    decision_notes: str | None
    decided_at: str | None


class DecisionRequest(BaseModel):
    decision: Literal["APPROVED", "REJECTED"]
    reviewer_id: str = Field(min_length=1)
    notes: str | None = None


class AuditEntryOut(BaseModel):
    from_state: str | None
    to_state: str
    actor: str
    notes: str | None
    at: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    checks: dict[str, str]
