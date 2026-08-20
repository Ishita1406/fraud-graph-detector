
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config
from fraud_graph.investigation_agent import InvestigationUnavailable, build_evidence, investigate_transaction
from fraud_graph.kafka_consumer import TransactionConsumer
from fraud_graph.kafka_producer import TransactionProducer
from fraud_graph.model import load_model
from fraud_graph.neo4j_loader import get_driver
from fraud_graph.realtime_pipeline import score_transaction
from fraud_graph.review import ReviewState, new_case, route_transaction
from fraud_graph.review_store import ReviewStore
from fraud_graph.schema import TransactionSchemaError, validate_transaction

logger = logging.getLogger("run_realtime_pipeline")

MODEL_PATH = config.PROJECT_ROOT / "models" / "xgb_fraud_model.json"

RISK_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-messages", type=int, default=None, help="stop after N predictions (default: run until idle-timeout or Ctrl+C)")
    parser.add_argument("--idle-timeout", type=float, default=None, help="stop after this many seconds with no new message")
    parser.add_argument("--group-id", type=str, default="realtime-fraud-pipeline")
    parser.add_argument(
        "--investigate-threshold",
        choices=["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"],
        default="NONE",
        help="run the Groq investigation agent for predictions at or above this risk category (default: NONE, i.e. never)",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()

    logger.info("loading model from %s", MODEL_PATH)
    model = load_model(MODEL_PATH)
    driver = get_driver()
    producer = TransactionProducer(topic=config.KAFKA_TOPIC_FRAUD_PREDICTIONS)
    consumer = TransactionConsumer(topics=[config.KAFKA_TOPIC_TRANSACTIONS], group_id=args.group_id)
    review_store = ReviewStore()

    stats = {"processed": 0, "rejected": 0, "errors": 0, "human_review": 0}

    def handle(payload: dict) -> None:
        try:
            transaction = validate_transaction(payload)
        except TransactionSchemaError as exc:
            stats["rejected"] += 1
            logger.warning("rejected transaction (schema): %s | payload=%s", exc, payload)
            return

        try:
            prediction = score_transaction(transaction, model, driver)
        except Exception:
            stats["errors"] += 1
            logger.exception("failed to score transaction_id=%s", transaction.get("transaction_id"))
            return

        payload = prediction.to_dict()

        # Human-review routing (independent of the Kafka payload/investigation flag
        # below): every transaction is classified, but only HIGH_RISK ones get a
        # persisted case -- LOW_RISK/MEDIUM_RISK never need a decision, so there's
        # nothing to audit for them.
        review_state = route_transaction(prediction.fraud_probability)
        evidence = None
        if review_state == ReviewState.HIGH_RISK:
            try:
                evidence = build_evidence(transaction, prediction, driver)
            except Exception:
                logger.exception("failed to build evidence for transaction_id=%s", prediction.transaction_id)

        investigation_payload = None
        investigation_error = None
        if (
            evidence is not None
            and args.investigate_threshold != "NONE"
            and RISK_ORDER.get(prediction.risk_category, 0) >= RISK_ORDER[args.investigate_threshold]
        ):
            try:
                report = investigate_transaction(evidence)
                investigation_payload = report.model_dump()
            except InvestigationUnavailable as exc:
                investigation_error = str(exc)

        if review_state == ReviewState.HIGH_RISK:
            try:
                case = new_case(
                    transaction,
                    prediction.fraud_probability,
                    prediction.risk_category,
                    prediction.graph_signals,
                    prediction.model_signals,
                    evidence=evidence.model_dump() if evidence is not None else None,
                    investigation=investigation_payload,
                    investigation_error=investigation_error,
                )
                case = review_store.create_case(case)
                stats["human_review"] += 1
                logger.info("case %s entered %s", case.case_id, case.state.value)
            except Exception:
                stats["errors"] += 1
                logger.exception("failed to create review case for transaction_id=%s", prediction.transaction_id)

        if investigation_payload is not None or investigation_error is not None:
            payload["investigation"] = investigation_payload
            payload["investigation_error"] = investigation_error

        try:
            producer.send(payload, key=prediction.transaction_id)
        except Exception:
            stats["errors"] += 1
            logger.exception("failed to publish prediction for transaction_id=%s", prediction.transaction_id)
            return

        stats["processed"] += 1
        logger.info(
            "scored transaction_id=%s probability=%.4f risk=%s%s",
            prediction.transaction_id,
            prediction.fraud_probability,
            prediction.risk_category,
            " investigated" if "investigation" in payload else "",
        )

    logger.info(
        "starting real-time pipeline: %s -> Neo4j -> XGBoost -> %s",
        config.KAFKA_TOPIC_TRANSACTIONS,
        config.KAFKA_TOPIC_FRAUD_PREDICTIONS,
    )
    try:
        consumer.poll_messages(handle, max_messages=args.max_messages, idle_timeout=args.idle_timeout)
    except KeyboardInterrupt:
        logger.info("interrupted")
    finally:
        producer.flush()
        consumer.close()
        review_store.close()
        driver.close()

    logger.info("done: %s", stats)


if __name__ == "__main__":
    main()
