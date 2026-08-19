from __future__ import annotations

import logging
from dataclasses import dataclass

import networkx as nx
import pandas as pd

from fraud_graph import graph_features as gf
from fraud_graph.graph_builder import UnionFind, build_transaction_graph

logger = logging.getLogger(__name__)

UNKNOWN_DISTANCE = -1


@dataclass
class GraphProfile:
    out_degree: dict[str, int]
    in_degree: dict[str, int]
    component_size: dict[str, int]
    pagerank: dict[str, float]
    distance_to_fraud: dict[str, int]
    suspicious_neighbor_count: dict[str, int]
    cycle_accounts: set[str]
    fraud_accounts: set[str]

    def features_for(self, account_id: str) -> dict[str, float]:
        out_d = self.out_degree.get(account_id, 0)
        in_d = self.in_degree.get(account_id, 0)
        comp_size = self.component_size.get(account_id, 1)
        return {
            "out_degree": out_d,
            "in_degree": in_d,
            "degree": out_d + in_d,
            "component_size": comp_size,
            "degree_centrality": (out_d + in_d) / max(comp_size - 1, 1),
            "pagerank": self.pagerank.get(account_id, 0.0),
            "distance_to_fraud": self.distance_to_fraud.get(account_id, UNKNOWN_DISTANCE),
            "suspicious_neighbor_count": self.suspicious_neighbor_count.get(account_id, 0),
            "cycle_indicator": int(account_id in self.cycle_accounts),
        }

    def attach(self, transactions: pd.DataFrame) -> pd.DataFrame:
        df = transactions.reset_index(drop=True)
        for prefix, col in (("orig", "name_orig"), ("dest", "name_dest")):
            ids = df[col]
            out_d = ids.map(self.out_degree).fillna(0)
            in_d = ids.map(self.in_degree).fillna(0)
            comp = ids.map(self.component_size).fillna(1)
            df[f"{prefix}_out_degree"] = out_d
            df[f"{prefix}_in_degree"] = in_d
            df[f"{prefix}_degree"] = out_d + in_d
            df[f"{prefix}_component_size"] = comp
            df[f"{prefix}_degree_centrality"] = (out_d + in_d) / (comp - 1).clip(lower=1)
            df[f"{prefix}_pagerank"] = ids.map(self.pagerank).fillna(0.0)
            df[f"{prefix}_distance_to_fraud"] = ids.map(self.distance_to_fraud).fillna(
                UNKNOWN_DISTANCE
            )
            df[f"{prefix}_suspicious_neighbor_count"] = ids.map(
                self.suspicious_neighbor_count
            ).fillna(0)
            df[f"{prefix}_cycle_indicator"] = ids.isin(self.cycle_accounts).astype(int)
        return df


def build_graph_profile(known_transactions: pd.DataFrame) -> GraphProfile:
    out_degree = known_transactions.groupby("name_orig").size().to_dict()
    in_degree = known_transactions.groupby("name_dest").size().to_dict()

    uf = UnionFind()
    for orig, dest in zip(known_transactions["name_orig"], known_transactions["name_dest"]):
        uf.union(orig, dest)
    component_size = uf.component_size_map()

    fraud_rows = known_transactions[known_transactions["is_fraud"] == 1]
    fraud_accounts = set(fraud_rows["name_orig"]) | set(fraud_rows["name_dest"])

    orig_hits = known_transactions[known_transactions["name_dest"].isin(fraud_accounts)]
    dest_hits = known_transactions[known_transactions["name_orig"].isin(fraud_accounts)]
    suspicious = orig_hits.groupby("name_orig")["name_dest"].nunique().to_dict()
    for account, count in dest_hits.groupby("name_dest")["name_orig"].nunique().items():
        suspicious[account] = suspicious.get(account, 0) + count

    ego_mask = known_transactions["name_orig"].isin(fraud_accounts) | known_transactions[
        "name_dest"
    ].isin(fraud_accounts)
    ego_transactions = known_transactions[ego_mask]

    pagerank: dict[str, float] = {}
    distance_to_fraud: dict[str, int] = {}
    cycle_accounts: set[str] = set()

    if len(ego_transactions) and fraud_accounts:
        ego_graph = build_transaction_graph(ego_transactions)
        pagerank = nx.pagerank(ego_graph, weight="amount")
        undirected = nx.Graph(ego_graph)
        reachable_fraud_sources = fraud_accounts & set(undirected.nodes)
        if reachable_fraud_sources:
            distance_to_fraud = nx.multi_source_dijkstra_path_length(
                undirected, reachable_fraud_sources, weight=None
            )
        for cycle in gf.detect_cycles(ego_graph, max_length=6):
            cycle_accounts.update(cycle)

    logger.info(
        "Graph profile built from %d transactions: %d fraud accounts, %d ego accounts",
        len(known_transactions),
        len(fraud_accounts),
        len(pagerank),
    )

    return GraphProfile(
        out_degree=out_degree,
        in_degree=in_degree,
        component_size=component_size,
        pagerank=pagerank,
        distance_to_fraud=distance_to_fraud,
        suspicious_neighbor_count=suspicious,
        cycle_accounts=cycle_accounts,
        fraud_accounts=fraud_accounts,
    )
