# Kafka Streaming

## Scope

Kafka carries **synthetic, real-time transaction events** — it is not fed
from the historical PaySim CSV. That dataset stays offline, used only for
training/evaluating the fraud model (Phases 1-5). This separation is
deliberate: real-time scoring (a later phase) will consume the synthetic
stream, not replay historical data.

## Broker

Single-node Apache Kafka (`apache/kafka:3.8.0`) in KRaft mode — no
Zookeeper, one container. Runs via `docker-compose.yml` alongside Neo4j.
Client port `9092` is exposed to the host.

## Topics

Created by `scripts/create_kafka_topics.py` (idempotent, retries until the
broker is reachable):

- `transactions` — synthetic transaction events (this phase's producer/consumer demo)
- `fraud_predictions` — reserved for the real-time scoring phase
- `alerts` — reserved for the human-review phase

## Transaction schema

Same fields as the standardized PaySim columns (see
`fraud_graph.preprocessing.COLUMN_RENAME_MAP`), plus two generator-only
fields not present in the historical dataset:

| field | notes |
|---|---|
| `transaction_id` | UUID, generated per event |
| `step` | PaySim-style simulated hour, 1-744, cycles |
| `timestamp` | wall-clock UTC ISO-8601, when the event was generated |
| `transaction_type` | CASH_OUT / PAYMENT / CASH_IN / TRANSFER / DEBIT |
| `amount`, `name_orig`, `old_balance_orig`, `new_balance_orig`, `name_dest`, `old_balance_dest`, `new_balance_dest` | same meaning as PaySim |
| `is_flagged_fraud` | PaySim's business rule: TRANSFER > 200,000 |
| `is_suspicious_pattern` | **generator-only**, not a PaySim field — 1 if this event was deliberately generated as a full-balance-draining TRANSFER/CASH_OUT to a reused "mule" account. Marks *synthetic test signal* for downstream consumers, not a ground-truth fraud label. |

## Producer (`src/fraud_graph/kafka_producer.py`, `scripts/run_producer.py`)

`TransactionGenerator` (`src/fraud_graph/transaction_generator.py`) is a
seeded RNG-driven generator, independent per instance — no shared/global
random state. Configurable via CLI flags:

```bash
.venv/bin/python scripts/run_producer.py \
  --rate 5 --count 1000 --seed 42 --suspicious-rate 0.02
```

- `--rate` events/second
- `--count` number of events (0 = run until Ctrl+C)
- `--seed` reproducible RNG seed (same seed -> same transaction content, timestamps naturally differ by wall clock)
- `--suspicious-rate` fraction of events that inject a suspicious drain-to-mule pattern

Producer config: `acks=all`, idempotent producer (`enable.idempotence=true`),
`message.timeout.ms=10000`. `TransactionProducer.send()` retries on
`KafkaException` with exponential backoff (up to 3 attempts) and backs off
on `BufferError` (local queue full) rather than dropping messages.
Delivery success/failure is tracked via the producer's delivery callback.

## Consumer (`src/fraud_graph/kafka_consumer.py`, `scripts/run_consumer.py`)

```bash
.venv/bin/python scripts/run_consumer.py --max-messages 200 --idle-timeout 30
```

Manual offset commits (`enable.auto.commit=false`) — a message is only
committed after its handler runs successfully, so a handler exception
leaves the offset uncommitted for redelivery instead of silently dropping
the message. Poll errors retry with exponential backoff (up to 3 attempts)
before giving up.

## Verifying the pipeline

```bash
docker compose up -d kafka
.venv/bin/python scripts/create_kafka_topics.py
.venv/bin/python scripts/run_producer.py --rate 20 --count 200 --seed 42 --suspicious-rate 0.05
.venv/bin/python scripts/run_consumer.py --max-messages 200 --idle-timeout 15
```

Producer output should report `delivered=200 failed=0`; the consumer
should log all 200 events (suspicious ones tagged `SUSPICIOUS`) and exit
with `consumed=200`.

## Not in this phase

No Neo4j wiring, no LLM, no real-time fraud scoring yet — this phase stops
once produce/consume is reliable. `fraud_predictions` and `alerts` topics
exist but nothing publishes to them yet.
