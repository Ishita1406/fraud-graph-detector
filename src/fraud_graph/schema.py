from __future__ import annotations

TRANSACTION_TYPES = {"CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"}

REQUIRED_FIELDS = (
    "transaction_id",
    "step",
    "transaction_type",
    "amount",
    "name_orig",
    "old_balance_orig",
    "new_balance_orig",
    "name_dest",
    "old_balance_dest",
    "new_balance_dest",
)

_NON_NEGATIVE_NUMERIC_FIELDS = (
    "amount",
    "old_balance_orig",
    "new_balance_orig",
    "old_balance_dest",
    "new_balance_dest",
)


class TransactionSchemaError(ValueError):
    """A transaction event does not match the expected PaySim-derived schema."""


def validate_transaction(payload: dict) -> dict:

    if not isinstance(payload, dict):
        raise TransactionSchemaError(f"expected a JSON object, got {type(payload).__name__}")

    missing = [f for f in REQUIRED_FIELDS if f not in payload]
    if missing:
        raise TransactionSchemaError(f"missing required field(s): {missing}")

    if not isinstance(payload["transaction_id"], str) or not payload["transaction_id"]:
        raise TransactionSchemaError("transaction_id must be a non-empty string")

    if not isinstance(payload["step"], int) or isinstance(payload["step"], bool) or payload["step"] < 1:
        raise TransactionSchemaError(f"step must be a positive int, got {payload['step']!r}")

    if payload["transaction_type"] not in TRANSACTION_TYPES:
        raise TransactionSchemaError(
            f"transaction_type must be one of {sorted(TRANSACTION_TYPES)}, got {payload['transaction_type']!r}"
        )

    for field in _NON_NEGATIVE_NUMERIC_FIELDS:
        value = payload[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise TransactionSchemaError(f"{field} must be a non-negative number, got {value!r}")

    for field in ("name_orig", "name_dest"):
        value = payload[field]
        if not isinstance(value, str) or not value or value[0] not in ("C", "M"):
            raise TransactionSchemaError(f"{field} must be a non-empty string starting with 'C' or 'M', got {value!r}")

    if payload["name_orig"] == payload["name_dest"]:
        raise TransactionSchemaError("name_orig and name_dest must differ")

    return payload
