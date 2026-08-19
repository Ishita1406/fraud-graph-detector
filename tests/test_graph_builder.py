import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config, graph_builder


def _dataset_already_cached() -> bool:
    cache_root = Path(config.KAGGLEHUB_CACHE)
    return any(cache_root.rglob("*.csv")) if cache_root.exists() else False


def test_node_type_for_account_uses_paysim_prefix_convention() -> None:
    assert graph_builder.node_type_for_account("M12345") == "merchant"
    assert graph_builder.node_type_for_account("C98765") == "customer"


def test_build_transaction_graph_from_small_dataframe() -> None:
    df = pd.DataFrame(
        {
            "step": [1, 1, 2],
            "transaction_type": ["TRANSFER", "CASH_OUT", "PAYMENT"],
            "amount": [100.0, 50.0, 25.0],
            "name_orig": ["C1", "C2", "C1"],
            "name_dest": ["C2", "C3", "M1"],
            "is_fraud": [1, 0, 0],
            "is_flagged_fraud": [0, 0, 0],
        }
    )
    graph = graph_builder.build_transaction_graph(df)

    assert graph.is_directed()
    assert graph.is_multigraph()
    assert graph.number_of_nodes() == 4  # C1, C2, C3, M1
    assert graph.number_of_edges() == 3
    assert graph.nodes["M1"]["node_type"] == "merchant"
    assert graph.nodes["C1"]["node_type"] == "customer"

    edge_data = graph.get_edge_data("C1", "C2")[0]
    assert edge_data["is_fraud"] is True
    assert edge_data["amount"] == 100.0


def test_union_find_groups_connected_accounts() -> None:
    uf = graph_builder._UnionFind()
    uf.union("A", "B")
    uf.union("B", "C")
    uf.union("X", "Y")
    sizes = uf.component_sizes()
    assert sorted(sizes) == [2, 3]


@pytest.mark.skipif(not _dataset_already_cached(), reason="PaySim CSV not downloaded yet")
def test_fraud_ego_graph_is_much_smaller_than_full_dataset() -> None:
    graph = graph_builder.build_fraud_ego_graph()
    assert 0 < graph.number_of_edges() < 500_000
    fraud_edges = sum(1 for *_, data in graph.edges(data=True) if data["is_fraud"])
    assert fraud_edges == 8213  # every known fraud transaction must be present
