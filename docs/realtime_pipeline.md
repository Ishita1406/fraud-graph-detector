# Real-Time Fraud Pipeline

## Flow

```
transactions (Kafka)
  -> validate schema
  -> update live graph (Neo4j)
  -> extract graph features (Neo4j, bounded neighborhood)
  -> combine with transaction features
  -> score with XGBoost (models/xgb_fraud_model.json)
  -> classify risk
  -> publish structured prediction
fraud_predictions (Kafka)
```

Entry point: `scripts/run_realtime_pipeline.py`. No LLM is involved anywhere in
this path -- the fraud probability and risk category come entirely from the
XGBoost model trained in the earlier phase.

## Live graph (Neo4j)

`src/fraud_graph/live_graph.py`:

- `ingest_transaction(driver, transaction)` -- writes one `(:Account)-[:TRANSACTION]->(:Account)`
  edge per event. Ground-truth `is_fraud` is **not** written (unknown at
  streaming time -- that's what this pipeline predicts); only the PaySim
  business-rule `is_flagged_fraud` is stored.
- `compute_account_graph_signals(driver, account_id)` -- pulls a bounded
  undirected neighborhood (`max_hops=2`, capped at 300 nodes) around the
  account in a single Cypher query, builds a small NetworkX graph from it,
  and derives the same feature set as the offline `GraphProfile` from
  Phase 4/5: out/in degree, component size, pagerank, distance to a
  known-fraud account, suspicious-neighbor count, cycle membership. This is
  an approximation of the offline full-dataset computation, scoped to a
  live per-transaction neighborhood instead -- justified because PaySim
  graphs are naturally fragmented into small components (see
  `reports/graph_report.md`), so a 2-hop neighborhood typically captures
  the whole relevant structure. No APOC/GDS plugin required.
- The live graph is layered on top of the historical fraud ego-subgraph
  already loaded into Neo4j in the earlier Neo4j phase (65,694 transactions,
  8,213 of them `is_fraud=true`) -- so `distance_to_fraud` and
  `suspicious_neighbor_count` have real signal from the first live event
  onward, not just after the stream itself accumulates fraud history.

**Retry policy:** `neo4j_loader.get_driver()` sets `max_transaction_retry_time=10s`.
Neo4j's own managed-transaction API (`session.execute_write`/`execute_read`,
used throughout `live_graph.py`) already retries transient failures
internally, bounded by that setting -- there is deliberately no second retry
loop wrapping it. (An earlier version of this code did add its own
retry-with-backoff on top, which multiplied the driver's own ~30s internal
retry budget across multiple outer attempts and made a Neo4j outage take
minutes to fail instead of seconds; verified and fixed during this phase.)

## Feature/prediction pipeline (`src/fraud_graph/realtime_pipeline.py`)

- `extract_graph_signals(driver, transaction)` -- the only I/O-touching
  piece; wraps `live_graph.compute_account_graph_signals` for both
  `name_orig` and `name_dest`.
- `build_feature_row(transaction, graph_signals)` -- pure, no I/O. Combines
  transaction-derived features (`fraud_graph.features.add_transaction_features`)
  with the graph signals into the exact `FEATURE_COLUMNS` row order the
  model expects. Testable with a hand-built `graph_signals` dict.
- `score_transaction(transaction, model, driver)` -- runs the full
  ingest -> extract -> combine -> predict -> classify sequence and returns
  a `PredictionRecord`.

## Structured prediction object

```json
{
  "transaction_id": "...",
  "fraud_probability": 0.71,
  "risk_category": "HIGH",
  "graph_signals": { "orig_out_degree": 1, "dest_pagerank": 0.46, "...": "..." },
  "model_signals": { "model_version": "xgb_fraud_model", "risk_bands": {...}, "top_features": [["orig_distance_to_fraud", 1.2], "..."] },
  "timestamp": "2026-08-20T14:19:56Z"
}
```

Published to `fraud_predictions`, keyed by `transaction_id`.

## Schema validation (`src/fraud_graph/schema.py`)

`validate_transaction(payload)` checks required fields, types, value ranges
(non-negative balances/amount, positive step, known `transaction_type`,
`C`/`M`-prefixed account ids, distinct orig/dest) and raises
`TransactionSchemaError` -- never anything else -- for malformed input.

## Failure handling in `scripts/run_realtime_pipeline.py`

Each consumed message goes through three independently-caught stages:

1. **Schema validation fails** -> logged at WARNING, message skipped, counted as `rejected`.
2. **Scoring fails** (Neo4j down, model error, etc.) -> logged at ERROR with the transaction id, counted as `errors`.
3. **Publishing the prediction fails** (Kafka down) -> logged at ERROR, counted as `errors`.

In every case the handler returns normally rather than raising, so the
consumer commits the offset and moves on to the next message -- a single
bad or unscoreable event never blocks or crashes the stream. This is a
deliberate at-most-once-per-attempt tradeoff: a transaction that fails to
score is logged and skipped rather than retried indefinitely against a
still-down dependency (Neo4j's own bounded internal retry already covers
the "brief blip" case).

## Verifying the pipeline

```bash
docker compose up -d kafka neo4j
.venv/bin/python scripts/create_kafka_topics.py
.venv/bin/python scripts/run_producer.py --rate 20 --count 200 --seed 42 --suspicious-rate 0.05
.venv/bin/python scripts/run_realtime_pipeline.py --idle-timeout 15
```

Verified live: 212-message backlog processed end-to-end with `errors=0,
rejected=0`; a fraud-like synthetic TRANSFER connected to a known
high-degree fraud-adjacent account scored 0.71 probability / HIGH risk,
versus 0.0005 / LOW for an ordinary PAYMENT to a fresh merchant account.

## Not in this phase

No LLM anywhere in the decision path. No human-review workflow, no
dashboard, no alerting logic beyond publishing to the (already-created,
still otherwise unused) `alerts` topic.
