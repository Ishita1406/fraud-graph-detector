import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config, preprocessing


def _dataset_already_cached() -> bool:
    """True if the PaySim CSV is already on disk, without triggering a download."""
    cache_root = Path(config.KAGGLEHUB_CACHE)
    return any(cache_root.rglob("*.csv")) if cache_root.exists() else False


def test_standardize_columns_renames_to_snake_case() -> None:
    raw = pd.DataFrame(
        {
            "step": [1],
            "type": ["TRANSFER"],
            "amount": [100.0],
            "nameOrig": ["C1"],
            "oldbalanceOrg": [200.0],
            "newbalanceOrig": [100.0],
            "nameDest": ["C2"],
            "oldbalanceDest": [0.0],
            "newbalanceDest": [100.0],
            "isFraud": [1],
            "isFlaggedFraud": [0],
        }
    )
    clean = preprocessing.standardize_columns(raw)
    assert list(clean.columns) == [
        "step",
        "transaction_type",
        "amount",
        "name_orig",
        "old_balance_orig",
        "new_balance_orig",
        "name_dest",
        "old_balance_dest",
        "new_balance_dest",
        "is_fraud",
        "is_flagged_fraud",
    ]


def test_fraud_label_and_graph_fields_are_real_columns() -> None:
    renamed_columns = set(preprocessing.COLUMN_RENAME_MAP.values())
    assert preprocessing.FRAUD_LABEL_COLUMN in renamed_columns
    assert preprocessing.BUSINESS_RULE_FLAG_COLUMN in renamed_columns
    for field in preprocessing.TRANSACTION_FIELDS:
        assert field in renamed_columns
    for field in preprocessing.GRAPH_FIELDS:
        assert field in renamed_columns


@pytest.mark.skipif(not _dataset_already_cached(), reason="PaySim CSV not downloaded yet")
def test_find_csv_path_resolves_to_existing_file() -> None:
    csv_path = preprocessing.find_csv_path()
    assert csv_path.exists()
    assert csv_path.suffix == ".csv"


@pytest.mark.skipif(not _dataset_already_cached(), reason="PaySim CSV not downloaded yet")
def test_compute_dataset_profile_matches_known_paysim_shape() -> None:
    profile = preprocessing.compute_dataset_profile(chunksize=1_000_000)

    assert profile.row_count == 6_362_620
    assert sum(profile.class_distribution.values()) == profile.row_count
    assert all(n == 0 for n in profile.missing_counts.values())
    assert 0 < profile.fraud_ratio < 0.01  # PaySim fraud is a small minority class
    assert set(profile.transaction_type_distribution) == {
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER",
    }
