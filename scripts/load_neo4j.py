"""Load the fraud ego subgraph (fraud-involved accounts + their other transactions)
into Neo4j. Run with: .venv/bin/python scripts/load_neo4j.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import graph_builder, neo4j_loader  # noqa: E402


def main() -> None:
    fraud_accounts = graph_builder.extract_fraud_accounts()
    transactions = graph_builder.extract_ego_subgraph_transactions(fraud_accounts)

    driver = neo4j_loader.get_driver()
    try:
        neo4j_loader.clear_database(driver)
        neo4j_loader.create_constraints(driver)

        t0 = time.time()
        count = neo4j_loader.load_transactions(driver, transactions)
        elapsed = time.time() - t0

        print(f"Loaded {count} transactions in {elapsed:.1f}s")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
