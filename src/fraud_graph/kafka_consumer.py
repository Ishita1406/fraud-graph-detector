from __future__ import annotations

import json
import logging
import time
from typing import Callable, Iterable

from confluent_kafka import Consumer, KafkaError, KafkaException

from fraud_graph import config

logger = logging.getLogger(__name__)

DEFAULT_CONSUMER_CONFIG = {
    "bootstrap.servers": config.KAFKA_BOOTSTRAP_SERVERS,
    "group.id": "transaction-consumer-demo",
    "auto.offset.reset": "earliest",
    "enable.auto.commit": False,
}


class TransactionConsumer:
    """Wraps confluent_kafka.Consumer with retry/backoff and manual offset commits."""

    def __init__(
        self,
        topics: Iterable[str] | None = None,
        group_id: str | None = None,
        consumer_config: dict | None = None,
    ) -> None:
        cfg = dict(DEFAULT_CONSUMER_CONFIG)
        if group_id:
            cfg["group.id"] = group_id
        if consumer_config:
            cfg.update(consumer_config)
        self.topics = list(topics) if topics else [config.KAFKA_TOPIC_TRANSACTIONS]
        self._consumer = Consumer(cfg)
        self._consumer.subscribe(self.topics)
        self._running = True

    def stop(self) -> None:
        self._running = False

    def poll_messages(
        self,
        handler: Callable[[dict], None],
        timeout: float = 1.0,
        max_messages: int | None = None,
        idle_timeout: float | None = None,
        max_retries: int = 3,
    ) -> int:
        """Poll and hand decoded JSON messages to `handler`, committing after each success.

        Stops after `max_messages`, after `idle_timeout` seconds with no new
        message, or when `stop()` is called.
        """
        count = 0
        last_message_time = time.monotonic()
        retries = 0
        while self._running:
            try:
                msg = self._consumer.poll(timeout)
            except KafkaException as exc:
                retries += 1
                if retries > max_retries:
                    logger.error("giving up polling after %d attempts: %s", retries, exc)
                    raise
                backoff = 0.5 * (2 ** (retries - 1))
                logger.warning("poll error (%s), retrying in %.1fs (attempt %d/%d)", exc, backoff, retries, max_retries)
                time.sleep(backoff)
                continue
            retries = 0

            if msg is None:
                if idle_timeout is not None and (time.monotonic() - last_message_time) > idle_timeout:
                    logger.info("idle timeout reached after %d message(s), stopping", count)
                    break
                continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                logger.error("consumer error: %s", msg.error())
                continue

            last_message_time = time.monotonic()
            try:
                payload = json.loads(msg.value().decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                logger.error("failed to decode message at offset %d: %s", msg.offset(), exc)
                self._consumer.commit(msg)
                continue

            try:
                handler(payload)
            except Exception:
                logger.exception("handler failed for message at offset %d; not committing", msg.offset())
                continue

            self._consumer.commit(msg)
            count += 1
            if max_messages is not None and count >= max_messages:
                break
        return count

    def close(self) -> None:
        self._consumer.close()
