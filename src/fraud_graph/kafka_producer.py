from __future__ import annotations

import json
import logging
import time

from confluent_kafka import KafkaException, Producer

from fraud_graph import config

logger = logging.getLogger(__name__)

DEFAULT_PRODUCER_CONFIG = {
    "bootstrap.servers": config.KAFKA_BOOTSTRAP_SERVERS,
    "acks": "all",
    "enable.idempotence": True,
    "linger.ms": 20,
    "message.timeout.ms": 10_000,
}


class TransactionProducer:
    """Wraps confluent_kafka.Producer with retry/backoff and delivery tracking."""

    def __init__(
        self,
        topic: str = config.KAFKA_TOPIC_TRANSACTIONS,
        bootstrap_servers: str | None = None,
        producer_config: dict | None = None,
    ) -> None:
        cfg = dict(DEFAULT_PRODUCER_CONFIG)
        if bootstrap_servers:
            cfg["bootstrap.servers"] = bootstrap_servers
        if producer_config:
            cfg.update(producer_config)
        self.topic = topic
        self._producer = Producer(cfg)
        self.sent = 0
        self.failed = 0

    def _delivery_callback(self, err, msg) -> None:
        if err is not None:
            self.failed += 1
            logger.error("delivery failed for key=%s: %s", msg.key(), err)
        else:
            self.sent += 1

    def send(self, message: dict, key: str | None = None, max_retries: int = 3) -> None:
        payload = json.dumps(message).encode("utf-8")
        key = str(key if key is not None else message.get("name_orig", "")).encode("utf-8")
        attempt = 0
        while True:
            try:
                self._producer.produce(self.topic, key=key, value=payload, callback=self._delivery_callback)
                self._producer.poll(0)
                return
            except BufferError:
                logger.warning("local producer queue full, polling to drain before retrying")
                self._producer.poll(0.5)
            except KafkaException as exc:
                attempt += 1
                if attempt > max_retries:
                    logger.error("giving up producing to %s after %d attempts: %s", self.topic, attempt, exc)
                    raise
                backoff = 0.5 * (2 ** (attempt - 1))
                logger.warning(
                    "produce error (%s), retrying in %.1fs (attempt %d/%d)", exc, backoff, attempt, max_retries
                )
                time.sleep(backoff)

    def flush(self, timeout: float = 10.0) -> int:
        return self._producer.flush(timeout)

    def close(self) -> None:
        self.flush()
