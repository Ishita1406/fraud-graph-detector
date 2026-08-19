import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph.features import (
    FEATURE_COLUMNS,
    add_transaction_features,
    build_feature_table,
)
from fraud_graph.graph_profile import build_graph_profile


@pytest.fixture
def transactions() -> pd.DataFrame:
    rows = [
        ("C1", "C2", 25, 1000.0, 1000.0, 0.0, 0.0, 1000.0, "TRANSFER", 1, 0),
        ("C3", "C4", 50, 200.0, 5000.0, 4800.0, 100.0, 300.0, "PAYMENT", 0, 0),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "name_orig",
            "name_dest",
            "step",
            "amount",
            "old_balance_orig",
            "new_balance_orig",
            "old_balance_dest",
            "new_balance_dest",
            "transaction_type",
            "is_fraud",
            "is_flagged_fraud",
        ],
    )


def test_add_transaction_features_derives_expected_values(transactions: pd.DataFrame) -> None:
    out = add_transaction_features(transactions)

    row0 = out.iloc[0]
    assert row0["step_of_day"] == 25 % 24
    assert row0["orig_balance_delta"] == 1000.0 - 0.0
    assert row0["dest_balance_delta"] == 1000.0 - 0.0
    assert row0["orig_new_balance_zero"] == 1  # account drained to zero
    assert row0["dest_old_balance_zero"] == 1  # fresh destination account

    row1 = out.iloc[1]
    assert row1["orig_new_balance_zero"] == 0
    assert row1["dest_old_balance_zero"] == 0


def test_build_feature_table_shape_and_dtype(transactions: pd.DataFrame) -> None:
    profile = build_graph_profile(transactions)
    X, y = build_feature_table(transactions, profile)

    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == len(transactions)
    assert str(X["transaction_type"].dtype) == "category"
    assert list(y) == [1, 0]
