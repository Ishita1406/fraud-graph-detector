from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from fraud_graph.api import dependencies as deps
from fraud_graph.api import schemas
from fraud_graph.api.services import graph_service
from fraud_graph.live_graph import DEFAULT_MAX_HOPS, DEFAULT_NEIGHBORHOOD_LIMIT

router = APIRouter(prefix="/graph", tags=["graph"])


@router.get("/neighborhood/{account_id}", response_model=schemas.GraphNeighborhoodResponse)
def get_neighborhood(
    account_id: str,
    max_hops: int = Query(DEFAULT_MAX_HOPS, ge=1, le=5),
    limit: int = Query(DEFAULT_NEIGHBORHOOD_LIMIT, ge=1, le=1000),
    driver=Depends(deps.get_neo4j_driver),
) -> dict:
    return graph_service.get_neighborhood(driver, account_id, max_hops=max_hops, limit=limit)
