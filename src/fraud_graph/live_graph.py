from __future__ import annotations

import logging
from datetime import datetime, timezone

import networkx as nx
from neo4j import Driver
from neo4j.exceptions import GqlError

from fraud_graph.graph_builder import node_type_for_account
from fraud_graph.graph_features import detect_cycles
from fraud_graph.graph_profile import UNKNOWN_DISTANCE

logger = logging.getLogger(__name__)

DEFAULT_MAX_HOPS = 2
DEFAULT_NEIGHBORHOOD_LIMIT = 300

_INGEST_QUERY = """
MERGE (orig:Account {id: $orig})
  ON CREATE SET orig:Customer
MERGE (dest:Account {id: $dest})
  ON CREATE SET dest:Customer
FOREACH (_ IN CASE WHEN $dest_is_merchant THEN [1] ELSE [] END |
  SET dest:Merchant
  REMOVE dest:Customer
)
CREATE (orig)-[:TRANSACTION {
  transaction_id: $transaction_id,
  step: $step,
  amount: $amount,
  type: $type,
  is_flagged_fraud: $is_flagged_fraud,
  ingested_at: $ingested_at
}]->(dest)
"""

# Bounded undirected neighborhood around the account: every edge whose
# endpoints are both within `max_hops` of it, capped at `limit` nodes. This
# is a live-graph approximation of the offline ego-subgraph approach from
# graph_profile.py -- cheap enough to run per transaction (no APOC/GDS
# plugin needed), and sufficient given PaySim-shaped graphs are naturally
# fragmented into small components (see reports/graph_report.md).
_NEIGHBORHOOD_QUERY = """
MATCH (a:Account {id: $account_id})-[:TRANSACTION*0..%d]-(b:Account)
WITH DISTINCT b LIMIT $limit
WITH collect(b.id) AS node_ids
MATCH (x:Account)-[t:TRANSACTION]->(y:Account)
WHERE x.id IN node_ids AND y.id IN node_ids
RETURN node_ids AS node_ids,
       collect({from: x.id, to: y.id, is_fraud: coalesce(t.is_fraud, false)}) AS edges
"""

_CONNECTED_ACCOUNTS_QUERY = """
MATCH (a:Account {id: $account_id})-[:TRANSACTION]-(b:Account)
RETURN DISTINCT b.id AS account_id
LIMIT $limit
"""

_VELOCITY_QUERY = """
MATCH (a:Account {id: $account_id})-[t:TRANSACTION]->()
WHERE t.step >= $min_step AND t.step <= $current_step
RETURN count(t) AS transaction_count
"""


def fetch_connected_accounts(driver: Driver, account_id: str, limit: int = 10) -> list[str]:
    """Direct (1-hop) neighbors of `account_id` in the live graph -- real evidence for the
    investigation agent's "connected accounts" field, never fabricated."""
    query = _CONNECTED_ACCOUNTS_QUERY

    def _read() -> list[str]:
        with driver.session() as session:
            records = session.execute_read(lambda tx: list(tx.run(query, account_id=account_id, limit=limit)))
            return [r["account_id"] for r in records]

    try:
        return _read()
    except (GqlError, OSError) as exc:
        logger.error("fetch_connected_accounts(%s) failed: %s", account_id, exc)
        raise


def fetch_transaction_velocity(
    driver: Driver, account_id: str, current_step: int, window_steps: int = 24
) -> dict:
    """Count of transactions `account_id` originated within the last `window_steps`
    simulated hours, ending at `current_step` -- a real, computed velocity signal
    (not an estimate) for the investigation agent."""
    query = _VELOCITY_QUERY
    min_step = max(current_step - window_steps, 0)

    def _read() -> int:
        with driver.session() as session:
            record = session.execute_read(
                lambda tx: tx.run(
                    query, account_id=account_id, min_step=min_step, current_step=current_step
                ).single()
            )
            return record["transaction_count"] if record else 0

    try:
        count = _read()
    except (GqlError, OSError) as exc:
        logger.error("fetch_transaction_velocity(%s) failed: %s", account_id, exc)
        raise

    return {
        "transactions_originated": count,
        "window_steps": window_steps,
        "as_of_step": current_step,
    }


def fetch_neighborhood(
    driver: Driver,
    account_id: str,
    max_hops: int = DEFAULT_MAX_HOPS,
    limit: int = DEFAULT_NEIGHBORHOOD_LIMIT,
) -> dict:
    """Raw bounded neighborhood (node ids + edges) around an account -- the same
    query compute_account_graph_signals derives its features from, exposed
    directly for callers (e.g. the API's graph endpoint) that want the graph
    structure itself rather than the computed signals."""
    query = _NEIGHBORHOOD_QUERY % max_hops

    def _read() -> dict:
        with driver.session() as session:
            record = session.execute_read(
                lambda tx: tx.run(query, account_id=account_id, limit=limit).single()
            )
            return record.data() if record else {"node_ids": [], "edges": []}

    try:
        result = _read()
    except (GqlError, OSError) as exc:
        logger.error("fetch_neighborhood(%s) failed: %s", account_id, exc)
        raise

    return {"nodes": result.get("node_ids") or [], "edges": result.get("edges") or []}


def ingest_transaction(driver: Driver, transaction: dict) -> None:
    """Write one live transaction into the Neo4j graph (the "update graph" pipeline step).

    Ground-truth `is_fraud` is deliberately not written here -- it isn't
    known at streaming time (that's what this pipeline predicts). Only the
    PaySim business-rule `is_flagged_fraud` is stored on the edge.

    Uses the driver's managed `execute_write`, which already retries
    transient failures internally (bounded by `max_transaction_retry_time`
    on the driver, see `neo4j_loader.get_driver`) -- no extra retry layer
    here, since stacking one on top of the driver's own backoff would
    multiply the worst-case delay instead of bounding it.
    """
    params = {
        "orig": transaction["name_orig"],
        "dest": transaction["name_dest"],
        "dest_is_merchant": node_type_for_account(transaction["name_dest"]) == "merchant",
        "transaction_id": transaction["transaction_id"],
        "step": int(transaction["step"]),
        "amount": float(transaction["amount"]),
        "type": str(transaction["transaction_type"]),
        "is_flagged_fraud": bool(transaction.get("is_flagged_fraud", 0)),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        with driver.session() as session:
            session.execute_write(lambda tx: tx.run(_INGEST_QUERY, **params).consume())
    except (GqlError, OSError) as exc:
        logger.error("ingest_transaction(%s) failed: %s", transaction["transaction_id"], exc)
        raise


def compute_account_graph_signals(
    driver: Driver,
    account_id: str,
    max_hops: int = DEFAULT_MAX_HOPS,
    neighborhood_limit: int = DEFAULT_NEIGHBORHOOD_LIMIT,
) -> dict:
    """Fetch `account_id`'s bounded live-graph neighborhood from Neo4j and derive the
    same feature set as the offline `GraphProfile.features_for()` -- out/in degree,
    component size, pagerank, distance to a known-fraud account, suspicious-neighbor
    count, cycle membership -- computed on that one small neighborhood instead of the
    whole dataset.
    """
    query = _NEIGHBORHOOD_QUERY % max_hops

    def _read() -> dict:
        with driver.session() as session:
            record = session.execute_read(
                lambda tx: tx.run(query, account_id=account_id, limit=neighborhood_limit).single()
            )
            return record.data() if record else {"node_ids": [], "edges": []}

    try:
        result = _read()
    except (GqlError, OSError) as exc:
        logger.error("compute_account_graph_signals(%s) failed: %s", account_id, exc)
        raise

    node_ids: list[str] = result.get("node_ids") or []
    edges: list[dict] = result.get("edges") or []

    if account_id not in node_ids:
        # Brand-new account with no transactions yet (common at inference time --
        # see project memory on PaySim's mostly one-time account ids).
        return {
            "out_degree": 0,
            "in_degree": 0,
            "degree": 0,
            "component_size": 1,
            "degree_centrality": 0.0,
            "pagerank": 0.0,
            "distance_to_fraud": UNKNOWN_DISTANCE,
            "suspicious_neighbor_count": 0,
            "cycle_indicator": 0,
        }

    graph = nx.MultiDiGraph()
    graph.add_nodes_from(node_ids)
    fraud_accounts: set[str] = set()
    for edge in edges:
        graph.add_edge(edge["from"], edge["to"])
        if edge["is_fraud"]:
            fraud_accounts.add(edge["from"])
            fraud_accounts.add(edge["to"])

    out_degree = graph.out_degree(account_id)
    in_degree = graph.in_degree(account_id)
    component_size = len(node_ids)

    pagerank = 0.0
    if graph.number_of_edges() > 0:
        pr = nx.pagerank(graph)
        pagerank = pr.get(account_id, 0.0)

    distance_to_fraud = UNKNOWN_DISTANCE
    if fraud_accounts:
        undirected = nx.Graph(graph)
        reachable = fraud_accounts & set(undirected.nodes)
        if reachable:
            lengths = nx.multi_source_dijkstra_path_length(undirected, reachable, weight=None)
            distance_to_fraud = lengths.get(account_id, UNKNOWN_DISTANCE)

    neighbors = set(graph.predecessors(account_id)) | set(graph.successors(account_id))
    suspicious_neighbor_count = len(neighbors & fraud_accounts)

    cycle_indicator = 0
    if graph.number_of_edges() >= 2:
        for cycle in detect_cycles(graph, max_length=max(6, max_hops * 2)):
            if account_id in cycle:
                cycle_indicator = 1
                break

    return {
        "out_degree": out_degree,
        "in_degree": in_degree,
        "degree": out_degree + in_degree,
        "component_size": component_size,
        "degree_centrality": (out_degree + in_degree) / max(component_size - 1, 1),
        "pagerank": pagerank,
        "distance_to_fraud": distance_to_fraud,
        "suspicious_neighbor_count": suspicious_neighbor_count,
        "cycle_indicator": cycle_indicator,
    }
