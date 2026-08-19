from __future__ import annotations

from neo4j import Driver

ACCOUNT_TRANSFERS = """
MATCH (a:Account {id: $account_id})-[t:TRANSACTION]->(b:Account)
RETURN a.id AS from_account, b.id AS to_account, t.type AS type,
       t.amount AS amount, t.step AS step
ORDER BY t.step
"""

SHARED_ENTITIES = """
MATCH (a:Account)-[:TRANSACTION]->(shared:Account)<-[:TRANSACTION]-(b:Account)
WHERE a <> b
RETURN shared.id AS shared_account, count(DISTINCT a) AS distinct_senders
ORDER BY distinct_senders DESC
LIMIT $limit
"""

HIGH_DEGREE_ACCOUNTS = """
MATCH (a:Account)
OPTIONAL MATCH (a)-[out:TRANSACTION]->()
OPTIONAL MATCH (a)<-[in:TRANSACTION]-()
WITH a, count(DISTINCT out) AS out_degree, count(DISTINCT in) AS in_degree
WHERE out_degree + in_degree > 0
RETURN a.id AS account, out_degree, in_degree, out_degree + in_degree AS total_degree
ORDER BY total_degree DESC
LIMIT $limit
"""

SUSPICIOUS_NEIGHBORHOODS = """
MATCH (a:Account)-[t:TRANSACTION]-()
WITH a, count(t) AS total_edges, sum(CASE WHEN t.is_fraud THEN 1 ELSE 0 END) AS fraud_edges
WHERE total_edges >= $min_edges
RETURN a.id AS account, total_edges, fraud_edges,
       toFloat(fraud_edges) / total_edges AS fraud_ratio
ORDER BY fraud_ratio DESC, total_edges DESC
LIMIT $limit
"""

TRANSACTION_PATH = """
MATCH p = shortestPath((a:Account {id: $source})-[:TRANSACTION*..6]->(b:Account {id: $target}))
RETURN [n IN nodes(p) | n.id] AS path, length(p) AS hops
"""

CIRCULAR_FLOWS = """
MATCH p = (a:Account)-[:TRANSACTION*2..6]->(a)
RETURN [n IN nodes(p) | n.id] AS cycle, length(p) AS cycle_length
LIMIT $limit
"""

CONNECTIONS_TO_FRAUD = """
MATCH (fraud_account:Account)-[:TRANSACTION {is_fraud: true}]-()
MATCH (fraud_account)-[other:TRANSACTION]-(connected:Account)
WHERE other.is_fraud = false
RETURN DISTINCT fraud_account.id AS fraud_account, connected.id AS connected_account,
       other.type AS via_transaction_type
LIMIT $limit
"""


def account_transfers(driver: Driver, account_id: str) -> list[dict]:
    with driver.session() as session:
        return [r.data() for r in session.run(ACCOUNT_TRANSFERS, account_id=account_id)]


def shared_entities(driver: Driver, limit: int = 25) -> list[dict]:
    with driver.session() as session:
        return [r.data() for r in session.run(SHARED_ENTITIES, limit=limit)]


def high_degree_accounts(driver: Driver, limit: int = 25) -> list[dict]:
    with driver.session() as session:
        return [r.data() for r in session.run(HIGH_DEGREE_ACCOUNTS, limit=limit)]


def suspicious_neighborhoods(driver: Driver, min_edges: int = 5, limit: int = 25) -> list[dict]:
    with driver.session() as session:
        return [
            r.data()
            for r in session.run(SUSPICIOUS_NEIGHBORHOODS, min_edges=min_edges, limit=limit)
        ]


def transaction_path(driver: Driver, source: str, target: str) -> list[dict]:
    with driver.session() as session:
        return [r.data() for r in session.run(TRANSACTION_PATH, source=source, target=target)]


def circular_flows(driver: Driver, limit: int = 25) -> list[dict]:
    with driver.session() as session:
        return [r.data() for r in session.run(CIRCULAR_FLOWS, limit=limit)]


def connections_to_fraud(driver: Driver, limit: int = 50) -> list[dict]:
    with driver.session() as session:
        return [r.data() for r in session.run(CONNECTIONS_TO_FRAUD, limit=limit)]
