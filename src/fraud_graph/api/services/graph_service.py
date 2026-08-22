from __future__ import annotations

from neo4j import Driver

from fraud_graph import live_graph
from fraud_graph.live_graph import DEFAULT_MAX_HOPS, DEFAULT_NEIGHBORHOOD_LIMIT


def get_neighborhood(
    driver: Driver,
    account_id: str,
    max_hops: int = DEFAULT_MAX_HOPS,
    limit: int = DEFAULT_NEIGHBORHOOD_LIMIT,
) -> dict:
    neighborhood = live_graph.fetch_neighborhood(driver, account_id, max_hops=max_hops, limit=limit)
    signals = live_graph.compute_account_graph_signals(
        driver, account_id, max_hops=max_hops, neighborhood_limit=limit
    )
    return {
        "account_id": account_id,
        "nodes": neighborhood["nodes"],
        "edges": neighborhood["edges"],
        "signals": signals,
    }
