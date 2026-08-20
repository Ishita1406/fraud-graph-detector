"""Demonstration consumer: reads synthetic transactions off the `transactions` Kafka topic and logs them."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config
from fraud_graph.kafka_consumer import TransactionConsumer

logger = logging.getLogger("run_consumer")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", type=str, default=config.KAFKA_TOPIC_TRANSACTIONS)
    parser.add_argument("--group-id", type=str, default="transaction-consumer-demo")
    parser.add_argument("--max-messages", type=int, default=None, help="stop after N messages (default: run until idle-timeout or Ctrl+C)")
    parser.add_argument("--idle-timeout", type=float, default=30.0, help="stop after this many seconds with no new message (default: 30.0)")
    return parser.parse_args()


def log_transaction(transaction: dict) -> None:
    flag = " SUSPICIOUS" if transaction.get("is_suspicious_pattern") else ""
    logger.info(
        "id=%s step=%s type=%s amount=%.2f orig=%s dest=%s%s",
        transaction.get("transaction_id"),
        transaction.get("step"),
        transaction.get("transaction_type"),
        transaction.get("amount", 0.0),
        transaction.get("name_orig"),
        transaction.get("name_dest"),
        flag,
    )


def main() -> None:
    logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()

    consumer = TransactionConsumer(topics=[args.topic], group_id=args.group_id)
    logger.info("consuming topic=%s group_id=%s", args.topic, args.group_id)
    try:
        count = consumer.poll_messages(
            handler=log_transaction,
            max_messages=args.max_messages,
            idle_timeout=args.idle_timeout,
        )
    except KeyboardInterrupt:
        logger.info("interrupted")
        count = 0
    finally:
        consumer.close()

    logger.info("done: consumed=%d", count)


if __name__ == "__main__":
    main()
