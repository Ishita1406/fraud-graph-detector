from __future__ import annotations

import pandas as pd

from fraud_graph.graph_profile import GraphProfile

TRANSACTION_FEATURE_COLUMNS = [
    "amount",
    "step_of_day",
    "old_balance_orig",
    "new_balance_orig",
    "old_balance_dest",
    "new_balance_dest",
    "orig_balance_delta",
    "dest_balance_delta",
    "orig_new_balance_zero",
    "dest_old_balance_zero",
    "amount_to_orig_balance_ratio",
    "transaction_type",
]

GRAPH_FEATURE_NAMES = [
    "out_degree",
    "in_degree",
    "degree",
    "component_size",
    "degree_centrality",
    "pagerank",
    "distance_to_fraud",
    "suspicious_neighbor_count",
    "cycle_indicator",
]
GRAPH_FEATURE_COLUMNS = [
    f"{prefix}_{name}" for prefix in ("orig", "dest") for name in GRAPH_FEATURE_NAMES
]

FEATURE_COLUMNS = TRANSACTION_FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS
LABEL_COLUMN = "is_fraud"


def add_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["step_of_day"] = (df["step"] % 24).astype("int32")
    df["orig_balance_delta"] = df["old_balance_orig"] - df["new_balance_orig"]
    df["dest_balance_delta"] = df["new_balance_dest"] - df["old_balance_dest"]
    df["orig_new_balance_zero"] = (df["new_balance_orig"] == 0).astype("int8")
    df["dest_old_balance_zero"] = (df["old_balance_dest"] == 0).astype("int8")
    df["amount_to_orig_balance_ratio"] = df["amount"] / (df["old_balance_orig"] + 1.0)
    return df


def build_feature_table(
    df: pd.DataFrame, profile: GraphProfile
) -> tuple[pd.DataFrame, pd.Series]:
    enriched = add_transaction_features(df)
    enriched = profile.attach(enriched)
    X = enriched[FEATURE_COLUMNS].copy()
    X["transaction_type"] = X["transaction_type"].astype("category")
    y = enriched[LABEL_COLUMN].astype(int)
    return X, y
