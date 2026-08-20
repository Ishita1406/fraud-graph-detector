import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph.schema import TransactionSchemaError, validate_transaction


def _valid_transaction() -> dict:
    return {
        "transaction_id": "abc-123",
        "step": 10,
        "timestamp": "2026-08-20T00:00:00+00:00",
        "transaction_type": "TRANSFER",
        "amount": 500.0,
        "name_orig": "C1000000000",
        "old_balance_orig": 500.0,
        "new_balance_orig": 0.0,
        "name_dest": "C2000000000",
        "old_balance_dest": 0.0,
        "new_balance_dest": 500.0,
        "is_flagged_fraud": 0,
    }


def test_valid_transaction_passes() -> None:
    transaction = _valid_transaction()
    assert validate_transaction(transaction) == transaction


def test_missing_field_rejected() -> None:
    transaction = _valid_transaction()
    del transaction["amount"]
    with pytest.raises(TransactionSchemaError, match="missing required field"):
        validate_transaction(transaction)


def test_unknown_transaction_type_rejected() -> None:
    transaction = _valid_transaction()
    transaction["transaction_type"] = "WIRE"
    with pytest.raises(TransactionSchemaError, match="transaction_type"):
        validate_transaction(transaction)


def test_negative_amount_rejected() -> None:
    transaction = _valid_transaction()
    transaction["amount"] = -10.0
    with pytest.raises(TransactionSchemaError, match="amount"):
        validate_transaction(transaction)


def test_negative_balance_rejected() -> None:
    transaction = _valid_transaction()
    transaction["old_balance_dest"] = -1.0
    with pytest.raises(TransactionSchemaError, match="old_balance_dest"):
        validate_transaction(transaction)


def test_bad_account_prefix_rejected() -> None:
    transaction = _valid_transaction()
    transaction["name_orig"] = "X1000000000"
    with pytest.raises(TransactionSchemaError, match="name_orig"):
        validate_transaction(transaction)


def test_same_orig_and_dest_rejected() -> None:
    transaction = _valid_transaction()
    transaction["name_dest"] = transaction["name_orig"]
    with pytest.raises(TransactionSchemaError, match="must differ"):
        validate_transaction(transaction)


def test_non_positive_step_rejected() -> None:
    transaction = _valid_transaction()
    transaction["step"] = 0
    with pytest.raises(TransactionSchemaError, match="step"):
        validate_transaction(transaction)


def test_non_dict_payload_rejected() -> None:
    with pytest.raises(TransactionSchemaError, match="JSON object"):
        validate_transaction(["not", "a", "dict"])
