from __future__ import annotations

import xgboost as xgb
from neo4j import Driver
from neo4j.exceptions import GqlError

from fraud_graph.review_store import ReviewStore


def check_health(model: xgb.XGBClassifier, driver: Driver, store: ReviewStore) -> dict:
    checks = {"model": "ok" if model is not None else "unavailable"}

    try:
        driver.verify_connectivity()
        checks["neo4j"] = "ok"
    except (GqlError, OSError) as exc:
        checks["neo4j"] = f"unavailable: {type(exc).__name__}"

    try:
        store.list_cases()
        checks["review_store"] = "ok"
    except Exception as exc:
        checks["review_store"] = f"unavailable: {type(exc).__name__}"

    status = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    return {"status": status, "checks": checks}
