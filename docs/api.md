# FastAPI Service

## Endpoints

```
POST /predictions                        score a transaction, route into human review if HIGH_RISK
GET  /transactions/{transaction_id}      look up a transaction already ingested into the live graph
POST /investigations                     score a transaction and run the Groq investigation agent over it
GET  /graph/neighborhood/{account_id}    bounded live-graph neighborhood (nodes/edges) + computed signals
GET  /alerts                             cases currently in a given ReviewState (default HUMAN_REVIEW)
GET  /review/cases                       list human-review cases, optionally filtered by state
GET  /review/cases/{case_id}             full case detail
POST /review/cases/{case_id}/decision    record an APPROVE/REJECT decision
GET  /review/cases/{case_id}/audit       audit trail for a case
GET  /health                             model/Neo4j/review-store reachability
```

Every response is a Pydantic model (`src/fraud_graph/api/schemas.py`) --
`PredictionResponse` exposes `fraud_probability`, `risk_category`,
`review_state`, `graph_evidence` (the live-graph signals), and `ml_evidence`
(model version, risk bands, top feature contributions). `InvestigationResponse`
carries the same ML fields plus the LLM's `investigation` (or
`investigation_error` if the LLM call failed -- the ML result is never
withheld over an LLM failure, matching `investigation_agent.investigate`'s
existing contract). `CaseOut` mirrors `review.Case` in full, including the
evidence bundle and LLM investigation if one was ever attached.

## Layering

Route handlers (`src/fraud_graph/api/routers/`) do no business logic -- they
validate the request, call one function in `src/fraud_graph/api/services/`,
and shape the response. The services call straight into the modules built in
earlier phases (`realtime_pipeline.score_transaction`, `investigation_agent`,
`live_graph`, `review`, `review_store`) rather than reimplementing anything.
`POST /predictions` mirrors `scripts/run_realtime_pipeline.py`'s per-message
handling exactly: every transaction is scored and routed, but only a
HIGH_RISK one gets a persisted, auditable case.

`POST /investigations` scores with `update_graph=False` -- it's meant for ad
hoc investigation of a transaction that may already have been submitted via
`/predictions` (which does ingest), so it must not risk writing the same
transaction into Neo4j twice.

Model, Neo4j driver, and `ReviewStore` are loaded once at startup
(`app.py`'s `lifespan`) and handed to route handlers via `Depends(...)`
(`dependencies.py`), which is also the seam tests use to substitute fakes.

## Error handling

Registered in `errors.py`, most-specific match wins:

```
TransactionSchemaError -> 422   (fails fraud_graph.schema.validate_transaction's rules)
KeyError                -> 404  (unknown transaction_id / case_id)
ValueError               -> 400  (e.g. deciding a case twice, or a case not in HUMAN_REVIEW)
GqlError / OSError       -> 503  (Neo4j unreachable -- GqlError is the base neo4j.exceptions
                                   shares between Neo4jError and DriverError/ServiceUnavailable)
Exception                -> 500  (never leaks the original message)
```

FastAPI's built-in 422 handling covers malformed request bodies (wrong
types, missing fields) before a handler even runs.

## A cross-cutting fix this phase needed

`ReviewStore` (`review_store.py`) was written for single-threaded callers
(the CLI, the Kafka consumer loop). FastAPI runs sync route handlers in a
threadpool, so the same `ReviewStore` instance -- one per process, shared
across all requests -- gets used from a different thread per request. The
default `sqlite3.connect()` rejects that outright
(`ProgrammingError: SQLite objects created in a thread can only be used in
that same thread`). Fixed by connecting with `check_same_thread=False` and
adding an `RLock` (reentrant -- `submit_decision` calls `get_case` while
already holding it) around every method that touches the connection. Caught
by the API test suite, not by inspection.

## Running it

```bash
docker compose up -d neo4j
.venv/bin/python scripts/run_api.py   # http://localhost:8000, docs at /docs
```

Verified live against real Neo4j + the trained model: `/predictions` scored
a real transaction end-to-end (live graph signals + XGBoost), `/transactions`
and `/graph/neighborhood` read back what had just been ingested, and the
full `/review/cases` decide -> `/review/cases/{id}/audit` -> `/alerts` cycle
was exercised against cases a real earlier pipeline run had queued.

## Not in this phase

No frontend beyond FastAPI's auto-generated `/docs`. No auth/authz on any
endpoint. No pagination on list endpoints (`/review/cases`, `/alerts`) --
fine at this data volume, worth revisiting if the review queue grows large.
