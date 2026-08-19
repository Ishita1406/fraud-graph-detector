import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph.graph_profile import UNKNOWN_DISTANCE, build_graph_profile


@pytest.fixture
def known_transactions() -> pd.DataFrame:
    # Fraud cluster: C3 -> C1 -> C2 (C1->C2 is fraud). C3 is a 1-hop neighbor of fraud.
    # Separate, disconnected cycle C4 -> C5 -> C6 -> C4, no fraud, no shared accounts.
    rows = [
        ("C1", "C2", 1, 1000.0, "TRANSFER", 1, 0),
        ("C3", "C1", 1, 500.0, "TRANSFER", 0, 0),
        ("C4", "C5", 2, 200.0, "CASH_OUT", 0, 0),
        ("C5", "C6", 2, 200.0, "CASH_OUT", 0, 0),
        ("C6", "C4", 2, 200.0, "CASH_OUT", 0, 0),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "name_orig",
            "name_dest",
            "step",
            "amount",
            "transaction_type",
            "is_fraud",
            "is_flagged_fraud",
        ],
    )


def test_fraud_accounts_extracted(known_transactions: pd.DataFrame) -> None:
    profile = build_graph_profile(known_transactions)
    assert profile.fraud_accounts == {"C1", "C2"}


def test_degree_and_component_size(known_transactions: pd.DataFrame) -> None:
    profile = build_graph_profile(known_transactions)
    assert profile.out_degree["C1"] == 1
    assert profile.in_degree["C1"] == 1
    assert profile.component_size["C1"] == 3  # {C1, C2, C3}
    assert profile.component_size["C4"] == 3  # {C4, C5, C6}


def test_suspicious_neighbor_count(known_transactions: pd.DataFrame) -> None:
    profile = build_graph_profile(known_transactions)
    assert profile.suspicious_neighbor_count.get("C3", 0) == 1  # sent to fraud account C1
    assert profile.suspicious_neighbor_count.get("C2", 0) == 1  # received from fraud account C1
    assert profile.suspicious_neighbor_count.get("C4", 0) == 0


def test_distance_to_fraud_within_ego_subgraph_only(known_transactions: pd.DataFrame) -> None:
    profile = build_graph_profile(known_transactions)
    assert profile.distance_to_fraud["C1"] == 0
    assert profile.distance_to_fraud["C2"] == 0
    assert profile.distance_to_fraud["C3"] == 1
    # C4/C5/C6 never transact with a fraud account, so they're outside the ego
    # subgraph entirely and get no computed distance.
    assert "C4" not in profile.distance_to_fraud


def test_cycle_detection_is_scoped_to_the_fraud_ego_subgraph(
    known_transactions: pd.DataFrame,
) -> None:
    profile = build_graph_profile(known_transactions)
    # C4->C5->C6->C4 is a real cycle, but it never touches a fraud account, so it
    # falls outside the ego subgraph cycle detection scope by design.
    assert profile.cycle_accounts == set()


def test_features_for_unknown_account_returns_safe_defaults(
    known_transactions: pd.DataFrame,
) -> None:
    profile = build_graph_profile(known_transactions)
    features = profile.features_for("C_NEVER_SEEN")
    assert features["out_degree"] == 0
    assert features["in_degree"] == 0
    assert features["component_size"] == 1
    assert features["distance_to_fraud"] == UNKNOWN_DISTANCE
    assert features["suspicious_neighbor_count"] == 0
    assert features["cycle_indicator"] == 0


def test_attach_matches_features_for(known_transactions: pd.DataFrame) -> None:
    profile = build_graph_profile(known_transactions)
    attached = profile.attach(known_transactions)

    expected = profile.features_for("C3")
    row = attached[attached["name_orig"] == "C3"].iloc[0]
    assert row["orig_out_degree"] == expected["out_degree"]
    assert row["orig_distance_to_fraud"] == expected["distance_to_fraud"]
    assert row["orig_suspicious_neighbor_count"] == expected["suspicious_neighbor_count"]
