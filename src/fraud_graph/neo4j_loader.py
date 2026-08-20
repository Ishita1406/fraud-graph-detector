from __future__ import annotations

import logging

import pandas as pd
from neo4j import Driver, GraphDatabase

from fraud_graph import config
from fraud_graph.graph_builder import node_type_for_account

logger = logging.getLogger(__name__)

BATCH_SIZE = 5000


DEFAULT_MAX_TRANSACTION_RETRY_TIME = 10.0  # seconds; bounds session.execute_write/execute_read's own internal retry


def get_driver(max_transaction_retry_time: float = DEFAULT_MAX_TRANSACTION_RETRY_TIME) -> Driver:
    return GraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
        max_transaction_retry_time=max_transaction_retry_time,
    )


def create_constraints(driver: Driver) -> None:
    with driver.session() as session:
        session.run(
            "CREATE CONSTRAINT account_id_unique IF NOT EXISTS "
            "FOR (a:Account) REQUIRE a.id IS UNIQUE"
        )
        session.run(
            "CREATE INDEX transaction_step_index IF NOT EXISTS "
            "FOR ()-[t:TRANSACTION]-() ON (t.step)"
        )
        session.run(
            "CREATE INDEX transaction_fraud_index IF NOT EXISTS "
            "FOR ()-[t:TRANSACTION]-() ON (t.is_fraud)"
        )


_LOAD_BATCH_QUERY = """
UNWIND $rows AS row
MERGE (orig:Account {id: row.orig})
  ON CREATE SET orig:Customer
MERGE (dest:Account {id: row.dest})
  ON CREATE SET dest:Customer
FOREACH (_ IN CASE WHEN row.dest_is_merchant THEN [1] ELSE [] END |
  SET dest:Merchant
  REMOVE dest:Customer
)
CREATE (orig)-[:TRANSACTION {
  step: row.step,
  amount: row.amount,
  type: row.type,
  is_fraud: row.is_fraud,
  is_flagged_fraud: row.is_flagged_fraud
}]->(dest)
"""


def _to_rows(transactions: pd.DataFrame) -> list[dict]:
    rows = []
    for r in transactions.itertuples(index=False):
        rows.append(
            {
                "orig": r.name_orig,
                "dest": r.name_dest,
                "dest_is_merchant": node_type_for_account(r.name_dest) == "merchant",
                "step": int(r.step),
                "amount": float(r.amount),
                "type": str(r.transaction_type),
                "is_fraud": bool(r.is_fraud),
                "is_flagged_fraud": bool(r.is_flagged_fraud),
            }
        )
    return rows


def load_transactions(driver: Driver, transactions: pd.DataFrame, batch_size: int = BATCH_SIZE) -> int:
    rows = _to_rows(transactions)
    with driver.session() as session:
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            session.run(_LOAD_BATCH_QUERY, rows=batch)
    logger.info("Loaded %d transactions into Neo4j", len(rows))
    return len(rows)


def clear_database(driver: Driver) -> None:
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
