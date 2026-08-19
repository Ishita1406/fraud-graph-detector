from __future__ import annotations

import logging
from dataclasses import dataclass

import networkx as nx
import pandas as pd

from fraud_graph.preprocessing import iter_chunks

logger = logging.getLogger(__name__)

MERCHANT_PREFIX = "M"


def node_type_for_account(account_id: str) -> str:
    """PaySim's own naming convention: account ids start with 'M' (merchant) or 'C' (customer)."""
    return "merchant" if account_id.startswith(MERCHANT_PREFIX) else "customer"


def extract_fraud_accounts(chunksize: int = 500_000) -> set[str]:
    """All account ids that appear as origin or destination of a fraudulent transaction."""
    accounts: set[str] = set()
    for chunk in iter_chunks(chunksize=chunksize):
        fraud_chunk = chunk[chunk["is_fraud"] == 1]
        if len(fraud_chunk):
            accounts.update(fraud_chunk["name_orig"])
            accounts.update(fraud_chunk["name_dest"])
    return accounts


def extract_ego_subgraph_transactions(
    accounts: set[str], chunksize: int = 500_000
) -> pd.DataFrame:
   
    matched: list[pd.DataFrame] = []
    for chunk in iter_chunks(chunksize=chunksize):
        mask = chunk["name_orig"].isin(accounts) | chunk["name_dest"].isin(accounts)
        if mask.any():
            matched.append(chunk[mask])
    if not matched:
        return pd.DataFrame(columns=next(iter_chunks(chunksize=1)).columns)
    return pd.concat(matched, ignore_index=True)


def build_transaction_graph(transactions: pd.DataFrame) -> nx.MultiDiGraph:

    graph = nx.MultiDiGraph()

    account_ids = pd.unique(
        pd.concat([transactions["name_orig"], transactions["name_dest"]], ignore_index=True)
    )
    for account_id in account_ids:
        graph.add_node(account_id, node_type=node_type_for_account(account_id))

    for row in transactions.itertuples(index=False):
        graph.add_edge(
            row.name_orig,
            row.name_dest,
            step=int(row.step),
            amount=float(row.amount),
            weight=float(row.amount),
            transaction_type=str(row.transaction_type),
            is_fraud=bool(row.is_fraud),
            is_flagged_fraud=bool(row.is_flagged_fraud),
        )

    logger.info(
        "Built graph: %d nodes, %d edges from %d transactions",
        graph.number_of_nodes(),
        graph.number_of_edges(),
        len(transactions),
    )
    return graph


def build_fraud_ego_graph(chunksize: int = 500_000) -> nx.MultiDiGraph:
    fraud_accounts = extract_fraud_accounts(chunksize=chunksize)
    transactions = extract_ego_subgraph_transactions(fraud_accounts, chunksize=chunksize)
    return build_transaction_graph(transactions)


class UnionFind:

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._size: dict[str, int] = {}

    def _find(self, x: str) -> str:
        if x not in self._parent:
            self._parent[x] = x
            self._size[x] = 1
            return x
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self._find(a), self._find(b)
        if ra == rb:
            return
        if self._size[ra] < self._size[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]

    def component_sizes(self) -> list[int]:
        sizes: dict[str, int] = {}
        for node in self._parent:
            root = self._find(node)
            sizes[root] = sizes.get(root, 0) + 1
        return sorted(sizes.values(), reverse=True)

    def component_size_map(self) -> dict[str, int]:
        return {node: self._size[self._find(node)] for node in self._parent}


@dataclass
class FullDatasetGraphStats:


    unique_accounts: int
    top_out_degree: list[tuple[str, int]]
    top_in_degree: list[tuple[str, int]]
    connected_component_count: int
    largest_component_size: int
    component_size_distribution: dict[str, int]  # bucketed, see compute_full_dataset_stats


def compute_full_dataset_stats(chunksize: int = 500_000, top_n: int = 10) -> FullDatasetGraphStats:

    out_degree: dict[str, int] = {}
    in_degree: dict[str, int] = {}
    uf = UnionFind()

    for chunk in iter_chunks(chunksize=chunksize):
        for account, count in chunk["name_orig"].value_counts().items():
            out_degree[account] = out_degree.get(account, 0) + int(count)
        for account, count in chunk["name_dest"].value_counts().items():
            in_degree[account] = in_degree.get(account, 0) + int(count)
        for orig, dest in zip(chunk["name_orig"], chunk["name_dest"]):
            uf.union(orig, dest)

    unique_accounts = len(set(out_degree) | set(in_degree))
    top_out = sorted(out_degree.items(), key=lambda kv: -kv[1])[:top_n]
    top_in = sorted(in_degree.items(), key=lambda kv: -kv[1])[:top_n]

    sizes = uf.component_sizes()
    buckets = {"1": 0, "2-10": 0, "11-100": 0, "101-1000": 0, "1000+": 0}
    for s in sizes:
        if s == 1:
            buckets["1"] += 1
        elif s <= 10:
            buckets["2-10"] += 1
        elif s <= 100:
            buckets["11-100"] += 1
        elif s <= 1000:
            buckets["101-1000"] += 1
        else:
            buckets["1000+"] += 1

    return FullDatasetGraphStats(
        unique_accounts=unique_accounts,
        top_out_degree=top_out,
        top_in_degree=top_in,
        connected_component_count=len(sizes),
        largest_component_size=sizes[0] if sizes else 0,
        component_size_distribution=buckets,
    )
