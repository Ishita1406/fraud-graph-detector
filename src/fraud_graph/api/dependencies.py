from __future__ import annotations

import xgboost as xgb
from fastapi import Request
from neo4j import Driver

from fraud_graph.review_store import ReviewStore


def get_model(request: Request) -> xgb.XGBClassifier:
    return request.app.state.model


def get_neo4j_driver(request: Request) -> Driver:
    return request.app.state.neo4j_driver


def get_review_store(request: Request) -> ReviewStore:
    return request.app.state.review_store
