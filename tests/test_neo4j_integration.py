import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import neo4j_loader


def _neo4j_reachable() -> bool:
    driver = neo4j_loader.get_driver()
    try:
        driver.verify_connectivity()
        return True
    except Exception:
        return False
    finally:
        driver.close()


pytestmark = pytest.mark.skipif(not _neo4j_reachable(), reason="Neo4j not reachable")


@pytest.fixture(scope="module")
def driver():
    d = neo4j_loader.get_driver()
    yield d
    d.close()


def test_account_nodes_exist(driver) -> None:
    with driver.session() as session:
        count = session.run("MATCH (a:Account) RETURN count(a) AS n").single()["n"]
    assert count > 0


def test_customer_and_merchant_labels_applied(driver) -> None:
    with driver.session() as session:
        customers = session.run("MATCH (a:Customer) RETURN count(a) AS n").single()["n"]
        merchants = session.run("MATCH (a:Merchant) RETURN count(a) AS n").single()["n"]
        total = session.run("MATCH (a:Account) RETURN count(a) AS n").single()["n"]
    assert customers > 0
    assert customers + merchants == total


def test_transaction_relationships_exist(driver) -> None:
    with driver.session() as session:
        count = session.run("MATCH ()-[t:TRANSACTION]->() RETURN count(t) AS n").single()["n"]
    assert count > 0


def test_fraud_relationships_present(driver) -> None:
    with driver.session() as session:
        count = session.run(
            "MATCH ()-[t:TRANSACTION {is_fraud: true}]->() RETURN count(t) AS n"
        ).single()["n"]
    assert count == 8213


def test_account_id_constraint_exists(driver) -> None:
    with driver.session() as session:
        constraints = session.run("SHOW CONSTRAINTS").data()
    names = {c["name"] for c in constraints}
    assert "account_id_unique" in names


def test_merchant_never_originates_a_transaction(driver) -> None:
    with driver.session() as session:
        count = session.run(
            "MATCH (m:Merchant)-[:TRANSACTION]->() RETURN count(m) AS n"
        ).single()["n"]
    assert count == 0
