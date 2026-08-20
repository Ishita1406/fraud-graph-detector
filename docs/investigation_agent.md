# Groq Investigation Agent

## Scope

The agent explains a fraud prediction that the XGBoost model already made --
it never makes or overrides a fraud determination itself. `fraud_probability`
and `risk_category` are ML outputs, treated by the agent as fixed ground
truth inputs, not something to recompute.

`src/fraud_graph/investigation_agent.py`. Entry point: `investigate(transaction,
prediction, driver)`, called from `scripts/run_realtime_pipeline.py` when
`--investigate-threshold` is set (off by default -- see below).

## Evidence (`Evidence`, a Pydantic model)

Built entirely from data already produced elsewhere in this pipeline --
nothing is invented for the agent to read:

| field | source |
|---|---|
| `transaction_id`, `fraud_probability`, `risk_category` | the ML `PredictionRecord` |
| `transaction_amount`, `transaction_type` | the transaction event |
| `transaction_velocity` | `live_graph.fetch_transaction_velocity` -- a real count of `name_orig`'s transactions in the last 24 simulated steps, from Neo4j |
| `graph_features` | the same `graph_signals` used for scoring (degree, pagerank, distance-to-fraud, etc.) |
| `connected_accounts` | `live_graph.fetch_connected_accounts` -- real 1-hop neighbors from Neo4j |
| `shared_devices`, `shared_ips` | always `null` -- this project has never collected device/IP data |
| `community_information` | connected-component size + degree centrality, from `graph_features` |
| `cycle_detection` | `orig`/`dest` cycle membership, from `graph_features` |
| `relevant_model_features` | `prediction.model_signals["top_features"]` -- the XGBoost `pred_contribs` output |
| `unavailable_fields` | always includes `shared_devices`, `shared_ips` |

## Output (`InvestigationReport`, Pydantic-validated)

```json
{
  "investigation_summary": "...",
  "suspicious_signals": ["..."],
  "supporting_evidence": ["..."],
  "reasoning": "...",
  "limitations": ["..."],
  "recommended_action": "NO_ACTION | MONITOR | MANUAL_REVIEW | ESCALATE_IMMEDIATELY"
}
```

`recommended_action` routes to a human review queue -- it is explicitly not
a fraud verdict, and the system prompt says so.

## Guardrails against inventing evidence

The system prompt (`SYSTEM_PROMPT`) is explicit and was tightened after live
testing surfaced a real failure mode:

- Never invent accounts, transactions, relationships, IPs, devices,
  locations, or fraud patterns not present in the evidence.
- Any null/empty field, or one listed in `unavailable_fields`, must be
  reported as unavailable, not guessed.
- `connected_accounts` is plain account IDs with **no** per-account fraud
  label. An early test run had the model describe several of them as
  "fraud-flagged" -- true only in the loose sense that `dest` itself was
  close to known fraud, not that those specific listed accounts were. Fixed
  by adding an explicit rule forbidding that inference; re-tested and the
  model now correctly scopes fraud-proximity claims to `orig`/`dest` only.

`InvestigationReport` is Pydantic-validated on the way back from Groq -- output
that doesn't parse as JSON, or doesn't fit the schema (e.g. an invented
`recommended_action` value), is treated as a failure, not silently accepted.

## Model and API key

- `GROQ_API_KEY` from `.env`, read via `fraud_graph.config` -- never logged,
  never included in any exception message this code raises (`InvestigationUnavailable`
  messages are always short, hand-written strings; SDK exceptions are logged
  by class name only, e.g. `RateLimitError`, never by their full text, since
  an SDK error's string form could in principle echo request details).
- Default model: `openai/gpt-oss-20b` (`GROQ_MODEL` in `.env`, 13 models were
  available on this account at the time of writing -- see `client.models.list()`).
  It's a reasoning model; `reasoning_effort="low"` is set explicitly. At the
  default effort a single call spent ~2700 tokens on hidden reasoning before
  ever emitting JSON, which blew past a naively-sized `max_tokens` and made
  Groq return a 400 "failed to validate JSON" with an empty completion.
  Low effort cut that to single digits of tokens with no quality loss for
  this structured-extraction task (verified side-by-side on the same
  transaction).

## Retries, timeout, and fallback

- `investigate_transaction(evidence, timeout=15.0, max_retries=3)` retries
  `APIConnectionError` / `APITimeoutError` / `RateLimitError` /
  `InternalServerError` / `APIStatusError` with exponential backoff
  (0.5s/1s/2s). `AuthenticationError` and `BadRequestError` are not retried
  (retrying won't fix a bad key or a malformed request).
- The Groq SDK also retries transient errors internally by default
  (`max_retries=2`) -- disabled (`max_retries=0` on the client) so this
  retry loop is the only one, not stacked underneath a second one. (The
  equivalent bug was found and fixed for the Neo4j driver in the real-time
  scoring phase; same fix applied here proactively after noticing the SDK's
  default during live testing -- confirmed via real 429 responses in the
  logs before the fix.)
- If `GROQ_API_KEY` is unset, or all retries are exhausted, or the response
  fails JSON/schema validation: `investigate()` catches
  `InvestigationUnavailable` (and any evidence-gathering failure, e.g. Neo4j
  down) and returns an `InvestigationResult` with `investigation=None` and
  `investigation_error` set -- `fraud_probability`/`risk_category` are
  always present regardless, since they come from the ML model, not the LLM.

## Pipeline integration

Off by default. `scripts/run_realtime_pipeline.py --investigate-threshold HIGH`
runs the agent only for predictions at or above that risk category (avoids
spending LLM calls scoring the ~99.9% of transactions that are obviously
legitimate); the published `fraud_predictions` payload then gains
`"investigation"` (the report, or `null`) and `"investigation_error"` keys.
Without the flag, the payload is byte-identical to the real-time scoring
phase's output.

## Verifying

```bash
.venv/bin/python -m pytest tests/test_investigation_agent.py -v

.venv/bin/python scripts/run_producer.py --rate 20 --count 60 --seed 4242 --suspicious-rate 0.1
.venv/bin/python scripts/run_realtime_pipeline.py --idle-timeout 15 --investigate-threshold HIGH
```

Verified live: a HIGH-risk synthetic TRANSFER produced a validated
`InvestigationReport` recommending `MANUAL_REVIEW`, correctly citing
`orig_distance_to_fraud`/`dest_distance_to_fraud` and explicitly noting
`shared_devices`/`shared_ips` as unavailable rather than guessing; stopping
Neo4j or clearing `GROQ_API_KEY` both still return the ML prediction with
`investigation=null` and a populated `investigation_error`.
