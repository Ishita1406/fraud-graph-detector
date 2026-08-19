import sys
from pathlib import Path

import networkx as nx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import graph_features as gf


def _edge(u, v, *, amount=100.0, ttype="TRANSFER", fraud=False, step=1):
    return (
        u,
        v,
        {
            "step": step,
            "amount": amount,
            "weight": amount,
            "transaction_type": ttype,
            "is_fraud": fraud,
            "is_flagged_fraud": False,
        },
    )


@pytest.fixture
def star_graph() -> nx.MultiDiGraph:
    """One hub account receiving from 4 distinct senders, one of which is fraud."""
    g = nx.MultiDiGraph()
    for name in ["hub", "s1", "s2", "s3", "s4"]:
        g.add_node(name, node_type="customer")
    g.add_edges_from(
        [
            _edge("s1", "hub"),
            _edge("s2", "hub"),
            _edge("s3", "hub"),
            _edge("s4", "hub", fraud=True),
        ]
    )
    return g


@pytest.fixture
def cycle_graph() -> nx.MultiDiGraph:
    """A -> B -> C -> A, a textbook circular transaction pattern, plus an isolated node."""
    g = nx.MultiDiGraph()
    for name in ["A", "B", "C", "isolated"]:
        g.add_node(name, node_type="customer")
    g.add_edges_from([_edge("A", "B"), _edge("B", "C"), _edge("C", "A")])
    return g


def test_degree_summary_ranks_hub_first(star_graph: nx.MultiDiGraph) -> None:
    summary = gf.degree_summary(star_graph, top_n=1)
    assert summary.iloc[0]["account"] == "hub"
    assert summary.iloc[0]["in_degree"] == 4
    assert summary.iloc[0]["out_degree"] == 0


def test_connected_components_summary(cycle_graph: nx.MultiDiGraph) -> None:
    result = gf.connected_components_summary(cycle_graph)
    assert result["component_count"] == 2  # {A,B,C} and {isolated}
    assert result["largest_component_size"] == 3


def test_shortest_path_between_found_and_not_found(star_graph: nx.MultiDiGraph) -> None:
    assert gf.shortest_path_between(star_graph, "s1", "hub") == ["s1", "hub"]
    assert gf.shortest_path_between(star_graph, "hub", "s1") is None  # wrong direction
    assert gf.shortest_path_between(star_graph, "s1", "does_not_exist") is None


def test_find_suspicious_hubs_ranks_by_fraud_ratio(star_graph: nx.MultiDiGraph) -> None:
    hubs = gf.find_suspicious_hubs(star_graph, min_degree=4)
    assert len(hubs) == 1
    assert hubs[0].account == "hub"
    assert hubs[0].fraud_edge_count == 1
    assert hubs[0].fraud_edge_ratio == pytest.approx(0.25)


def test_detect_cycles_finds_the_planted_cycle(cycle_graph: nx.MultiDiGraph) -> None:
    cycles = gf.detect_cycles(cycle_graph, max_length=6)
    assert len(cycles) == 1
    assert set(cycles[0]) == {"A", "B", "C"}


def test_detect_cycles_empty_when_acyclic(star_graph: nx.MultiDiGraph) -> None:
    assert gf.detect_cycles(star_graph, max_length=6) == []


def test_fan_pattern_summary_detects_fan_in(star_graph: nx.MultiDiGraph) -> None:
    result = gf.fan_pattern_summary(star_graph, fan_in_threshold=4, fan_out_threshold=4)
    assert result["fan_in_accounts"] == ["hub"]
    assert result["fan_out_accounts"] == []


def test_centrality_summary_shape(star_graph: nx.MultiDiGraph) -> None:
    df = gf.centrality_summary(star_graph, top_n=5, betweenness_sample_k=5)
    assert set(df.columns) >= {"account", "degree_centrality", "pagerank", "betweenness_centrality"}
    assert df.iloc[0]["account"] == "hub"  # highest pagerank
