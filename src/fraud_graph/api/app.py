from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from fraud_graph import config
from fraud_graph.api.errors import register_exception_handlers
from fraud_graph.api.routers import alerts, graph, health, investigations, predictions, review, transactions
from fraud_graph.model import load_model
from fraud_graph.neo4j_loader import get_driver
from fraud_graph.review_store import ReviewStore

logger = logging.getLogger(__name__)

MODEL_PATH = config.PROJECT_ROOT / "models" / "xgb_fraud_model.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model(MODEL_PATH)
    app.state.neo4j_driver = get_driver()
    app.state.review_store = ReviewStore()
    logger.info("fraud graph API started")
    yield
    app.state.review_store.close()
    app.state.neo4j_driver.close()


def create_app() -> FastAPI:
    app = FastAPI(title="Fraud Graph Intelligence API", lifespan=lifespan)
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(predictions.router)
    app.include_router(transactions.router)
    app.include_router(investigations.router)
    app.include_router(graph.router)
    app.include_router(alerts.router)
    app.include_router(review.router)
    return app


app = create_app()
