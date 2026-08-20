"""Generate synthetic PaySim-schema transactions and stream them to the `transactions` Kafka topic."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config
from fraud_graph.kafka_producer import TransactionProducer
from fraud_graph.transaction_generator import TransactionGenerator

logger = logging.getLogger("run_producer")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=float, default=5.0, help="events per second (default: 5.0)")
    parser.add_argument("--count", type=int, default=1000, help="number of events to send, 0 = run until Ctrl+C (default: 1000)")
    parser.add_argument("--seed", type=int, default=42, help="random seed for reproducibility (default: 42)")
    parser.add_argument("--suspicious-rate", type=float, default=0.02, help="fraction of events with a suspicious pattern (default: 0.02)")
    parser.add_argument("--topic", type=str, default=config.KAFKA_TOPIC_TRANSACTIONS)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    count = None if args.count <= 0 else args.count

    generator = TransactionGenerator(seed=args.seed, suspicious_rate=args.suspicious_rate)
    producer = TransactionProducer(topic=args.topic)

    logger.info("streaming to topic=%s rate=%.2f/s count=%s seed=%d", args.topic, args.rate, count, args.seed)
    sent = 0
    try:
        for transaction in generator.stream(rate=args.rate, count=count):
            producer.send(transaction.to_dict())
            sent += 1
            if sent % 100 == 0:
                logger.info("produced %d events so far", sent)
    except KeyboardInterrupt:
        logger.info("interrupted, flushing remaining messages")
    finally:
        producer.flush()

    logger.info("done: produced=%d delivered=%d failed=%d", sent, producer.sent, producer.failed)


if __name__ == "__main__":
    main()
