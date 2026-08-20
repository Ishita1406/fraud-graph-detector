"""Create the Kafka topics this project needs (idempotent, retries until the broker is reachable)."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from confluent_kafka.admin import AdminClient, NewTopic

from fraud_graph import config

TOPICS = [
    config.KAFKA_TOPIC_TRANSACTIONS,
    config.KAFKA_TOPIC_FRAUD_PREDICTIONS,
    config.KAFKA_TOPIC_ALERTS,
]


def create_topics(bootstrap_servers: str | None = None, num_partitions: int = 1, max_retries: int = 10) -> None:
    admin = AdminClient({"bootstrap.servers": bootstrap_servers or config.KAFKA_BOOTSTRAP_SERVERS})

    existing = None
    for attempt in range(1, max_retries + 1):
        try:
            existing = set(admin.list_topics(timeout=5).topics.keys())
            break
        except Exception as exc:
            if attempt == max_retries:
                raise
            backoff = min(2 * attempt, 10)
            print(f"broker not reachable yet ({exc}); retrying in {backoff}s ({attempt}/{max_retries})")
            time.sleep(backoff)

    to_create = [t for t in TOPICS if t not in existing]
    if not to_create:
        print(f"all topics already exist: {TOPICS}")
        return

    new_topics = [NewTopic(t, num_partitions=num_partitions, replication_factor=1) for t in to_create]
    futures = admin.create_topics(new_topics)
    for topic, future in futures.items():
        try:
            future.result()
            print(f"created topic: {topic}")
        except Exception as exc:
            print(f"failed to create topic {topic}: {exc}")
            raise


if __name__ == "__main__":
    create_topics()
