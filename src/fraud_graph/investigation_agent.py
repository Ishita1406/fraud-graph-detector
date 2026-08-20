from __future__ import annotations

import json
import logging
import time
from typing import Literal

import groq
from neo4j import Driver
from pydantic import BaseModel, Field, ValidationError

from fraud_graph import config
from fraud_graph.live_graph import fetch_connected_accounts, fetch_transaction_velocity
from fraud_graph.realtime_pipeline import PredictionRecord

logger = logging.getLogger(__name__)

RECOMMENDED_ACTIONS = ("NO_ACTION", "MONITOR", "MANUAL_REVIEW", "ESCALATE_IMMEDIATELY")

# Fields this pipeline has never collected anywhere (PaySim and the synthetic
# generator carry no device/IP data) -- always reported as unavailable rather
# than silently omitted, so the agent is told explicitly not to guess at them.
_ALWAYS_UNAVAILABLE_FIELDS = ("shared_devices", "shared_ips")


class InvestigationUnavailable(Exception):
    """Raised whenever the LLM investigation could not be produced -- missing key,
    auth failure, network/timeout/rate-limit exhaustion, or invalid output that
    failed schema validation. Callers should catch this and fall back to the ML
    prediction alone; the message is always a short, safe, human-written string
    (never a raw SDK exception, so it can never echo request headers/keys)."""


class Evidence(BaseModel):
    """Structured evidence handed to the LLM. Every field here is either a real
    value computed elsewhere in this pipeline (never invented) or explicitly
    null/empty with the field name listed in `unavailable_fields`."""

    transaction_id: str
    fraud_probability: float
    risk_category: str
    transaction_amount: float
    transaction_type: str
    transaction_velocity: dict = Field(description="transactions originated by name_orig in a recent step window")
    graph_features: dict = Field(description="orig_*/dest_* graph signals from the live Neo4j graph")
    connected_accounts: list[str] = Field(description="accounts directly (1-hop) connected to orig or dest")
    shared_devices: list[str] | None = Field(default=None, description="null if device data is unavailable")
    shared_ips: list[str] | None = Field(default=None, description="null if IP data is unavailable")
    community_information: dict = Field(description="connected-component size and centrality for orig/dest")
    cycle_detection: dict = Field(description="whether orig/dest participate in a detected transaction cycle")
    relevant_model_features: list[tuple[str, float]] = Field(
        description="top XGBoost feature contributions for this prediction"
    )
    unavailable_fields: list[str] = Field(
        default_factory=list, description="evidence categories with no data for this transaction"
    )


class InvestigationReport(BaseModel):
    """The LLM's structured output. Pydantic-validated -- if the model returns
    anything that doesn't fit this shape, that is treated as a failure (see
    InvestigationUnavailable), not silently coerced."""

    investigation_summary: str
    suspicious_signals: list[str]
    supporting_evidence: list[str]
    reasoning: str
    limitations: list[str]
    recommended_action: Literal["NO_ACTION", "MONITOR", "MANUAL_REVIEW", "ESCALATE_IMMEDIATELY"]


class InvestigationResult(BaseModel):
    """What the system returns for every transaction. `fraud_probability` and
    `risk_category` always come from the ML model and are always present.
    `investigation` is populated only if the LLM call succeeded and validated;
    otherwise it is null and `investigation_error` explains why -- the ML
    prediction itself is never withheld because of an LLM failure."""

    transaction_id: str
    fraud_probability: float
    risk_category: str
    investigation: InvestigationReport | None = None
    investigation_error: str | None = None


SYSTEM_PROMPT = """You are a fraud investigation assistant supporting a human reviewer.

A machine learning model has ALREADY computed the fraud probability and risk
category below. That score is a ground-truth input to you: you must NOT
recompute it, second-guess it, or produce your own independent fraud
determination. Your job is to explain what the provided evidence does and
does not support, and to recommend a review workflow action -- not a fraud
verdict.

Strict rules:
- Use ONLY the evidence in the user message. Never invent accounts,
  transactions, relationships, IP addresses, devices, locations, or fraud
  patterns that are not present in that evidence.
- Any field that is null, an empty list/object, or listed under
  "unavailable_fields" has no data. You MUST say so explicitly wherever it is
  relevant to your summary or reasoning -- never guess or fabricate a
  plausible-sounding value for it.
- "connected_accounts" is a plain list of account IDs with no per-account
  fraud label attached. Do not describe any of them as "fraud-flagged",
  "known fraudulent", or similar unless a specific field elsewhere in the
  evidence says so for that exact account -- it does not. distance_to_fraud
  and suspicious_neighbor_count describe orig/dest's own proximity to fraud
  in the graph, not a property of the accounts listed in connected_accounts.
- "recommended_action" must be exactly one of: NO_ACTION, MONITOR,
  MANUAL_REVIEW, ESCALATE_IMMEDIATELY. It routes the case to a human review
  queue; it is not a statement that fraud did or did not occur.

Respond with a single JSON object with exactly these keys: investigation_summary
(string), suspicious_signals (array of strings), supporting_evidence (array of
strings), reasoning (string), limitations (array of strings), recommended_action
(one of the four values above). No other text, no markdown fences."""


def build_evidence(transaction: dict, prediction: PredictionRecord, driver: Driver) -> Evidence:
    orig, dest = transaction["name_orig"], transaction["name_dest"]
    graph_signals = prediction.graph_signals

    connected = set(fetch_connected_accounts(driver, orig)) | set(fetch_connected_accounts(driver, dest))
    connected.discard(orig)
    connected.discard(dest)

    velocity = fetch_transaction_velocity(driver, orig, int(transaction["step"]))

    community_information = {
        "orig_connected_component_size": graph_signals.get("orig_component_size"),
        "dest_connected_component_size": graph_signals.get("dest_component_size"),
        "orig_degree_centrality": graph_signals.get("orig_degree_centrality"),
        "dest_degree_centrality": graph_signals.get("dest_degree_centrality"),
    }
    cycle_detection = {
        "orig_in_detected_cycle": bool(graph_signals.get("orig_cycle_indicator")),
        "dest_in_detected_cycle": bool(graph_signals.get("dest_cycle_indicator")),
    }

    return Evidence(
        transaction_id=prediction.transaction_id,
        fraud_probability=prediction.fraud_probability,
        risk_category=prediction.risk_category,
        transaction_amount=float(transaction["amount"]),
        transaction_type=str(transaction["transaction_type"]),
        transaction_velocity=velocity,
        graph_features=graph_signals,
        connected_accounts=sorted(connected),
        shared_devices=None,
        shared_ips=None,
        community_information=community_information,
        cycle_detection=cycle_detection,
        relevant_model_features=[tuple(pair) for pair in prediction.model_signals.get("top_features", [])],
        unavailable_fields=list(_ALWAYS_UNAVAILABLE_FIELDS),
    )


def _call_groq(evidence: Evidence, model: str, timeout: float) -> str:
    """Isolated so tests can monkeypatch it without a real API key or network access.

    `reasoning_effort="low"` matters here: gpt-oss-family models on Groq spend
    hidden reasoning tokens before the visible JSON, and at the default effort
    that consumed ~2700 tokens per call (verified) -- enough to blow past a
    naive max_tokens budget and get a 400 "failed to validate JSON" from Groq
    with an empty completion. Low effort keeps reasoning to single digits of
    tokens without hurting output quality for this structured-extraction task.
    """
    # max_retries=0: the SDK retries transient errors internally by default
    # (2 attempts, honoring Retry-After) -- disabled here so our own explicit
    # retry loop in investigate_transaction is the single source of retry
    # policy, not stacked on top of it (see the equivalent Neo4j fix in
    # neo4j_loader.get_driver / live_graph.py for why that matters).
    client = groq.Groq(api_key=config.GROQ_API_KEY, timeout=timeout, max_retries=0)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": evidence.model_dump_json()},
        ],
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=2048,
        reasoning_effort="low",
    )
    return response.choices[0].message.content


def investigate_transaction(
    evidence: Evidence,
    model: str = config.GROQ_MODEL,
    timeout: float = 15.0,
    max_retries: int = 3,
) -> InvestigationReport:
    """Call Groq and validate its output into an InvestigationReport, or raise
    InvestigationUnavailable. Never logs a raw SDK exception (only its class
    name) so an API key can never end up in logs via an echoed request/header.
    """
    if not config.GROQ_API_KEY:
        raise InvestigationUnavailable("GROQ_API_KEY is not configured")

    raw: str | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw = _call_groq(evidence, model, timeout)
            break
        except groq.AuthenticationError:
            logger.error("Groq authentication failed -- check GROQ_API_KEY (not retrying)")
            raise InvestigationUnavailable("Groq authentication failed") from None
        except groq.BadRequestError as exc:
            logger.error("Groq rejected the request (%s, not retrying)", type(exc).__name__)
            raise InvestigationUnavailable("Groq rejected the request") from None
        except (
            groq.APIConnectionError,
            groq.APITimeoutError,
            groq.RateLimitError,
            groq.InternalServerError,
            groq.APIStatusError,
        ) as exc:
            if attempt >= max_retries:
                logger.error("Groq call failed after %d attempt(s): %s", attempt, type(exc).__name__)
                raise InvestigationUnavailable(f"Groq call failed: {type(exc).__name__}") from None
            backoff = 0.5 * (2 ** (attempt - 1))
            logger.warning(
                "Groq call failed (%s), retrying in %.1fs (attempt %d/%d)",
                type(exc).__name__, backoff, attempt, max_retries,
            )
            time.sleep(backoff)

    if raw is None:
        raise InvestigationUnavailable("Groq call failed")

    try:
        report = InvestigationReport.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError) as exc:
        logger.error("Groq response failed schema validation: %s", type(exc).__name__)
        raise InvestigationUnavailable("Groq response failed schema validation") from None

    return report


def investigate(transaction: dict, prediction: PredictionRecord, driver: Driver) -> InvestigationResult:
    """Build evidence, run the LLM investigation, and always return a result --
    the ML prediction is present whether or not the LLM succeeded."""
    try:
        evidence = build_evidence(transaction, prediction, driver)
        report = investigate_transaction(evidence)
        return InvestigationResult(
            transaction_id=prediction.transaction_id,
            fraud_probability=prediction.fraud_probability,
            risk_category=prediction.risk_category,
            investigation=report,
            investigation_error=None,
        )
    except InvestigationUnavailable as exc:
        logger.warning("investigation unavailable for transaction_id=%s: %s", prediction.transaction_id, exc)
        return InvestigationResult(
            transaction_id=prediction.transaction_id,
            fraud_probability=prediction.fraud_probability,
            risk_category=prediction.risk_category,
            investigation=None,
            investigation_error=str(exc),
        )
    except Exception as exc:
        # Evidence gathering itself failed (e.g. Neo4j unreachable for the extra
        # connected-accounts/velocity queries) -- still never withhold the
        # already-computed ML prediction over this. Logged by class name only,
        # consistent with the "never log raw SDK exceptions" policy above.
        logger.error(
            "investigation evidence gathering failed for transaction_id=%s: %s",
            prediction.transaction_id, type(exc).__name__,
        )
        return InvestigationResult(
            transaction_id=prediction.transaction_id,
            fraud_probability=prediction.fraud_probability,
            risk_category=prediction.risk_category,
            investigation=None,
            investigation_error=f"evidence gathering failed: {type(exc).__name__}",
        )
