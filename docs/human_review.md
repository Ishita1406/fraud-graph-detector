# Human-in-the-Loop Review

## Two separate "risk" axes -- don't conflate them

- **`risk_category`** (`LOW`/`MEDIUM`/`HIGH`/`CRITICAL`): the ML model's own
  probability bands, in place since the real-time scoring phase
  (`fraud_graph.predict.RISK_BANDS`). Used for e.g. the investigation
  agent's `--investigate-threshold`.
- **`ReviewState`** (`LOW_RISK`/`MEDIUM_RISK`/`HIGH_RISK`/`HUMAN_REVIEW`/
  `APPROVED`/`REJECTED`), this phase: the review workflow's own routing +
  lifecycle state, driven by two independently configurable thresholds.

They happen to use similar words but are different systems on purpose --
review routing thresholds should be tunable (e.g. for reviewer capacity)
without touching the model's own probability bands.

## Routing (`src/fraud_graph/review.py`)

```
fraud_probability >= HIGH_RISK_THRESHOLD  -> HIGH_RISK  -> auto-advances to HUMAN_REVIEW
fraud_probability <  LOW_RISK_THRESHOLD   -> LOW_RISK    (terminal, no review)
otherwise                                 -> MEDIUM_RISK (terminal, no review)
```

`LOW_RISK_THRESHOLD` (default `0.1`) and `HIGH_RISK_THRESHOLD` (default `0.5`)
are read from `.env` via `fraud_graph.config`, not hardcoded -- `route_transaction`
also accepts explicit overrides for testing. Defaults were chosen to line up
with the existing ML `risk_category` bands (`MEDIUM` starts at 0.1, `HIGH` at
0.5) so the two systems agree in the common case even though they're
independent. Misconfiguring `LOW_RISK_THRESHOLD >= HIGH_RISK_THRESHOLD`
raises immediately rather than silently producing a nonsensical routing.

Only `HIGH_RISK` transactions get a persisted case -- `LOW_RISK`/`MEDIUM_RISK`
are logged but never stored, since there's no decision to audit for a
transaction nobody needs to review.

## Case storage (`src/fraud_graph/review_store.py`)

SQLite, one local file (`data/review_store.sqlite3`, gitignored) -- no new
Docker service, consistent with this project's "minimal dependencies per
phase" approach. Two tables: `cases` (current state + everything a reviewer
needs to see) and `audit_log` (append-only, every transition ever made).

## What the reviewer sees (`ReviewStore.get_case`)

Everything asked for, all pulled from data already computed elsewhere in the
pipeline -- nothing recomputed or invented for the review UI:

| field | source |
|---|---|
| `transaction` | the raw transaction event |
| `fraud_probability`, `risk_category` | the ML prediction |
| `graph_signals` | the live-graph features used for scoring |
| `model_signals` | XGBoost's top feature contributions |
| `evidence` | the same structured `Evidence` bundle built for the investigation agent (transaction velocity, connected accounts, community info, cycle detection, unavailable fields) -- built once per HIGH_RISK transaction and shared with the LLM call rather than recomputed |
| `investigation` | the LLM's `InvestigationReport`, if `--investigate-threshold` was set and it succeeded; `null` otherwise |
| `investigation_error` | why the investigation is missing, if it failed |

## Decisions (`ReviewStore.submit_decision`)

The only path in the entire codebase to `APPROVED` or `REJECTED`. Enforced,
not just documented:

- Requires a non-empty `reviewer_id` -- there is no default, no "system"
  actor allowed here, and nothing else in the codebase (including
  `investigation_agent.py`, verified by grep) ever calls this function or
  references `ReviewState.APPROVED`/`REJECTED`. The LLM's
  `recommended_action` is stored on the case for a human to read; nothing
  reads it back to drive a state change.
- Requires the case to currently be in `HUMAN_REVIEW` -- raises on a
  not-yet-queued case, an already-decided case, or an unknown case id.
  A case can be decided exactly once.
- Every decision is written to `audit_log` with the reviewer id, an
  optional note, and a timestamp, alongside the two system-generated
  transitions from case creation (`None -> HIGH_RISK -> HUMAN_REVIEW`) --
  the complete history for any case is `ReviewStore.get_audit_log(case_id)`.

## Reviewer CLI (`scripts/review_queue.py`)

```bash
.venv/bin/python scripts/review_queue.py list
.venv/bin/python scripts/review_queue.py show <case_id>
.venv/bin/python scripts/review_queue.py decide <case_id> --decision APPROVED --reviewer-id alice --notes "..."
.venv/bin/python scripts/review_queue.py audit <case_id>
```

## Pipeline integration

Unconditional in `scripts/run_realtime_pipeline.py` (not behind a flag, unlike
the investigation agent) -- every transaction is routed, and `HIGH_RISK` ones
always get a case, since "high-risk transactions enter human review" is a
firm rule, not an opt-in enrichment. This never changes the published
`fraud_predictions` Kafka payload shape (case storage is a separate local
side effect), so it doesn't affect the real-time scoring phase's tests or
contract.

## Verified live

Ran a 60-event batch through the real pipeline: 18 of 354 backlog messages
routed to `HIGH_RISK` -> `HUMAN_REVIEW`, each with a full case record
(evidence included). Used the CLI to inspect one, approve it with a reviewer
id and notes, confirmed the three-entry audit trail
(`HIGH_RISK -> HUMAN_REVIEW -> APPROVED`), and confirmed attempting to decide
the same case again is rejected (`"not HUMAN_REVIEW"`).

## Not in this phase

No reviewer authentication/authorization (reviewer_id is a free-text
identifier, not tied to a real auth system), no notification/paging on new
HUMAN_REVIEW cases, no UI beyond the CLI, no automatic action taken on
APPROVED/REJECTED (e.g. no downstream blocking logic) -- purely the
decision record itself.
