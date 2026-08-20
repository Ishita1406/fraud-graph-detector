import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config
from fraud_graph.kafka_consumer import TransactionConsumer
from fraud_graph.kafka_producer import TransactionProducer
from fraud_graph.model import load_model
from fraud_graph.realtime_pipeline import score_transaction
from fraud_graph.schema import validate_transaction

MODEL_PATH = config.PROJECT_ROOT / "models" / "xgb_fraud_model.json"


def _kafka_reachable() -> bool:
    try:
        from confluent_kafka.admin import AdminClient

        admin = AdminClient({"bootstrap.servers": config.KAFKA_BOOTSTRAP_SERVERS})
        admin.list_topics(timeout=3)
        return True
    except Exception:
        return False


def _neo4j_reachable() -> bool:
    from fraud_graph.neo4j_loader import get_driver

    driver = get_driver()
    try:
        driver.verify_connectivity()
        return True
    except Exception:
        return False
    finally:
        driver.close()


pytestmark = [
    pytest.mark.skipif(not _kafka_reachable(), reason="Kafka not reachable"),
    pytest.mark.skipif(not _neo4j_reachable(), reason="Neo4j not reachable"),
    pytest.mark.skipif(not MODEL_PATH.exists(), reason="trained model not present"),
]


def test_transactions_to_fraud_predictions_round_trip() -> None:
    """Exercises the exact pipeline steps run_realtime_pipeline.py wires together:
    validate schema -> score against the live Neo4j graph -> publish to
    fraud_predictions -- using real Kafka topics and a real trained model.
    """
    from fraud_graph.neo4j_loader import get_driver

    transaction_id = str(uuid.uuid4())
    raw_event = {
        "transaction_id": transaction_id,
        "step": 42,
        "timestamp": "2026-08-20T00:00:00+00:00",
        "transaction_type": "TRANSFER",
        "amount": 42_000.0,
        "name_orig": f"C{uuid.uuid4().int % 10**10}",
        "old_balance_orig": 42_000.0,
        "new_balance_orig": 0.0,
        "name_dest": f"C{uuid.uuid4().int % 10**10}",
        "old_balance_dest": 0.0,
        "new_balance_dest": 42_000.0,
        "is_flagged_fraud": 0,
        "is_suspicious_pattern": 1,
    }

    producer = TransactionProducer(topic=config.KAFKA_TOPIC_TRANSACTIONS)
    producer.send(raw_event)
    producer.flush()
    assert producer.failed == 0

    model = load_model(MODEL_PATH)
    driver = get_driver()
    prediction_producer = TransactionProducer(topic=config.KAFKA_TOPIC_FRAUD_PREDICTIONS)

    received_transactions = []

    def consume_and_score(payload: dict) -> None:
        received_transactions.append(payload)
        if payload["transaction_id"] != transaction_id:
            return
        transaction = validate_transaction(payload)
        prediction = score_transaction(transaction, model, driver)
        prediction_producer.send(prediction.to_dict(), key=prediction.transaction_id)

    consumer = TransactionConsumer(
        topics=[config.KAFKA_TOPIC_TRANSACTIONS],
        group_id=f"test-e2e-{uuid.uuid4().hex[:8]}",
        consumer_config={"auto.offset.reset": "earliest"},
    )
    try:
        consumer.poll_messages(consume_and_score, idle_timeout=10.0)
    finally:
        consumer.close()
        prediction_producer.flush()
        driver.close()

    assert any(t["transaction_id"] == transaction_id for t in received_transactions)

    received_predictions = []

    def collect(payload: dict) -> None:
        received_predictions.append(payload)

    prediction_consumer = TransactionConsumer(
        topics=[config.KAFKA_TOPIC_FRAUD_PREDICTIONS],
        group_id=f"test-e2e-predictions-{uuid.uuid4().hex[:8]}",
        consumer_config={"auto.offset.reset": "earliest"},
    )
    try:
        prediction_consumer.poll_messages(collect, idle_timeout=10.0)
    finally:
        prediction_consumer.close()

    matching = [p for p in received_predictions if p["transaction_id"] == transaction_id]
    assert len(matching) == 1
    prediction = matching[0]
    assert set(prediction.keys()) == {
        "transaction_id",
        "fraud_probability",
        "risk_category",
        "graph_signals",
        "model_signals",
        "timestamp",
    }
    assert 0.0 <= prediction["fraud_probability"] <= 1.0
    assert prediction["risk_category"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
