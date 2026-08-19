from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import pandas as pd


def degree_summary(graph: nx.MultiDiGraph, top_n: int = 10) -> pd.DataFrame:
    rows = [
        {
            "account": node,
            "node_type": graph.nodes[node].get("node_type", "unknown"),
            "in_degree": graph.in_degree(node),
            "out_degree": graph.out_degree(node),
            "total_degree": graph.in_degree(node) + graph.out_degree(node),
        }
        for node in graph.nodes
    ]
    df = pd.DataFrame(rows).sort_values("total_degree", ascending=False)
    return df.head(top_n) if top_n else df


def connected_components_summary(graph: nx.MultiDiGraph) -> dict:

    components = list(nx.weakly_connected_components(graph))
    sizes = sorted((len(c) for c in components), reverse=True)
    return {
        "component_count": len(components),
        "largest_component_size": sizes[0] if sizes else 0,
        "component_sizes": sizes,
    }


def shortest_path_between(
    graph: nx.MultiDiGraph, source: str, target: str
) -> list[str] | None:
    if source not in graph or target not in graph:
        return None
    try:
        return nx.shortest_path(graph, source=source, target=target)
    except nx.NetworkXNoPath:
        return None


def centrality_summary(
    graph: nx.MultiDiGraph, top_n: int = 10, betweenness_sample_k: int = 200
) -> pd.DataFrame:
 
    simple = nx.DiGraph(graph) 
    degree_c = nx.degree_centrality(simple)
    pagerank = nx.pagerank(graph, weight="amount")
    k = min(betweenness_sample_k, simple.number_of_nodes())
    betweenness = nx.betweenness_centrality(simple, k=k, seed=42)

    df = pd.DataFrame(
        {
            "account": list(simple.nodes),
        }
    )
    df["degree_centrality"] = df["account"].map(degree_c)
    df["pagerank"] = df["account"].map(pagerank)
    df["betweenness_centrality"] = df["account"].map(betweenness)
    df = df.sort_values("pagerank", ascending=False)
    return df.head(top_n) if top_n else df


@dataclass
class SuspiciousHub:
    account: str
    node_type: str
    in_degree: int
    out_degree: int
    distinct_counterparties: int
    fraud_edge_count: int
    fraud_edge_ratio: float


def find_suspicious_hubs(graph: nx.MultiDiGraph, min_degree: int = 5) -> list[SuspiciousHub]:

    hubs = []
    for node in graph.nodes:
        in_deg = graph.in_degree(node)
        out_deg = graph.out_degree(node)
        total_deg = in_deg + out_deg
        if total_deg < min_degree:
            continue

        neighbors = set(graph.predecessors(node)) | set(graph.successors(node))
        edges = list(graph.in_edges(node, data=True)) + list(graph.out_edges(node, data=True))
        fraud_edges = sum(1 for *_, data in edges if data.get("is_fraud"))

        hubs.append(
            SuspiciousHub(
                account=node,
                node_type=graph.nodes[node].get("node_type", "unknown"),
                in_degree=in_deg,
                out_degree=out_deg,
                distinct_counterparties=len(neighbors),
                fraud_edge_count=fraud_edges,
                fraud_edge_ratio=fraud_edges / len(edges) if edges else 0.0,
            )
        )
    hubs.sort(key=lambda h: (h.fraud_edge_ratio, h.distinct_counterparties), reverse=True)
    return hubs


def detect_cycles(graph: nx.MultiDiGraph, max_length: int = 6) -> list[list[str]]:

    simple = nx.DiGraph(graph)
    cycles = []
    for cycle in nx.simple_cycles(simple, length_bound=max_length):
        if len(cycle) > 1:  # exclude trivial self-loops of length 1
            cycles.append(cycle)
    return cycles


def fan_pattern_summary(
    graph: nx.MultiDiGraph, fan_in_threshold: int = 5, fan_out_threshold: int = 5
) -> dict:

    fan_in = [
        node
        for node in graph.nodes
        if len(set(graph.predecessors(node))) >= fan_in_threshold
    ]
    fan_out = [
        node
        for node in graph.nodes
        if len(set(graph.successors(node))) >= fan_out_threshold
    ]
    return {
        "fan_in_accounts": sorted(
            fan_in, key=lambda n: len(set(graph.predecessors(n))), reverse=True
        ),
        "fan_out_accounts": sorted(
            fan_out, key=lambda n: len(set(graph.successors(n))), reverse=True
        ),
    }
