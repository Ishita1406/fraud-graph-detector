import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config
from fraud_graph.kafka_consumer import TransactionConsumer
from fraud_graph.kafka_producer import TransactionProducer
from fraud_graph.transaction_generator import TransactionGenerator


def _kafka_reachable() -> bool:
    try:
        from confluent_kafka.admin import AdminClient

        admin = AdminClient({"bootstrap.servers": config.KAFKA_BOOTSTRAP_SERVERS})
        admin.list_topics(timeout=3)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _kafka_reachable(), reason="Kafka not reachable")


def test_producer_to_consumer_round_trip() -> None:
    topic = config.KAFKA_TOPIC_TRANSACTIONS
    group_id = f"test-round-trip-{uuid.uuid4().hex[:8]}"

    generator = TransactionGenerator(seed=123, suspicious_rate=0.0)
    sent = [generator.generate_one().to_dict() for _ in range(5)]
    sent_ids = {t["transaction_id"] for t in sent}

    producer = TransactionProducer(topic=topic)
    for transaction in sent:
        producer.send(transaction)
    producer.flush()
    assert producer.failed == 0

    consumer = TransactionConsumer(topics=[topic], group_id=group_id, consumer_config={"auto.offset.reset": "earliest"})
    received_ids = set()

    def handler(payload: dict) -> None:
        received_ids.add(payload["transaction_id"])

    try:
        consumer.poll_messages(handler, max_messages=None, idle_timeout=10.0)
    finally:
        consumer.close()

    assert sent_ids <= received_ids
