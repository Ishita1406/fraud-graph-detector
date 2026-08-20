import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph.transaction_generator import (
    FLAGGED_FRAUD_AMOUNT_THRESHOLD,
    FRAUD_CAPABLE_TYPES,
    TRANSACTION_TYPES,
    TransactionGenerator,
)


def _without_timestamp(transactions):
    out = []
    for t in transactions:
        d = t.to_dict()
        d.pop("timestamp")
        out.append(d)
    return out


def test_same_seed_is_reproducible() -> None:
    a = _without_timestamp(TransactionGenerator(seed=42, suspicious_rate=0.05).generate(200))
    b = _without_timestamp(TransactionGenerator(seed=42, suspicious_rate=0.05).generate(200))
    assert a == b


def test_different_seed_differs() -> None:
    a = _without_timestamp(TransactionGenerator(seed=42, suspicious_rate=0.05).generate(200))
    b = _without_timestamp(TransactionGenerator(seed=99, suspicious_rate=0.05).generate(200))
    assert a != b


def test_transaction_fields_are_valid() -> None:
    for t in TransactionGenerator(seed=1).generate(500):
        assert t.transaction_type in TRANSACTION_TYPES
        assert t.amount > 0
        assert t.name_orig.startswith("C")
        assert t.name_dest[0] in ("C", "M")
        assert t.new_balance_orig >= 0
        if t.transaction_type == "PAYMENT":
            assert t.name_dest.startswith("M")
        assert t.is_flagged_fraud in (0, 1)
        assert t.is_suspicious_pattern in (0, 1)


def test_suspicious_patterns_drain_the_origin_account() -> None:
    suspicious = [t for t in TransactionGenerator(seed=7, suspicious_rate=0.5).generate(200) if t.is_suspicious_pattern]
    assert suspicious
    for t in suspicious:
        assert t.transaction_type in FRAUD_CAPABLE_TYPES
        assert t.new_balance_orig == 0.0
        assert t.amount == t.old_balance_orig


def test_suspicious_rate_zero_produces_no_suspicious_events() -> None:
    transactions = TransactionGenerator(seed=1, suspicious_rate=0.0).generate(300)
    assert all(t.is_suspicious_pattern == 0 for t in transactions)


def test_flagged_fraud_matches_paysim_business_rule() -> None:
    for t in TransactionGenerator(seed=3, suspicious_rate=0.1).generate(500):
        expected = int(t.transaction_type == "TRANSFER" and t.amount > FLAGGED_FRAUD_AMOUNT_THRESHOLD)
        assert t.is_flagged_fraud == expected


def test_stream_paces_by_rate() -> None:
    import time

    start = time.monotonic()
    events = list(TransactionGenerator(seed=1).stream(rate=20.0, count=10))
    elapsed = time.monotonic() - start
    assert len(events) == 10
    assert elapsed >= 0.4  # ~10 events at 20/s should take roughly 0.5s
