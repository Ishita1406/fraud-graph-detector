from __future__ import annotations

from neo4j import Driver

_TRANSACTION_QUERY = """
MATCH (a:Account)-[t:TRANSACTION {transaction_id: $transaction_id}]->(b:Account)
RETURN t.transaction_id AS transaction_id, a.id AS from_account, b.id AS to_account,
       t.type AS transaction_type, t.amount AS amount, t.step AS step,
       t.is_flagged_fraud AS is_flagged_fraud, t.ingested_at AS ingested_at
"""


def get_transaction(driver: Driver, transaction_id: str) -> dict:
    with driver.session() as session:
        record = session.execute_read(
            lambda tx: tx.run(_TRANSACTION_QUERY, transaction_id=transaction_id).single()
        )
    if record is None:
        raise KeyError(f"no transaction with id {transaction_id!r}")
    return record.data()
