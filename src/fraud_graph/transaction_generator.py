from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterator

TRANSACTION_TYPES = ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]
# Matches the observed type distribution in reports/eda_report.md.
TRANSACTION_TYPE_WEIGHTS = [0.3517, 0.3382, 0.2200, 0.0838, 0.0065]
FRAUD_CAPABLE_TYPES = ["TRANSFER", "CASH_OUT"]
FLAGGED_FRAUD_AMOUNT_THRESHOLD = 200_000.0
STEP_RANGE = 744  # PaySim simulates 744 hourly steps (30 days)
MULE_POOL_SIZE = 5


@dataclass
class SyntheticTransaction:
    transaction_id: str
    step: int
    timestamp: str
    transaction_type: str
    amount: float
    name_orig: str
    old_balance_orig: float
    new_balance_orig: float
    name_dest: str
    old_balance_dest: float
    new_balance_dest: float
    is_flagged_fraud: int
    is_suspicious_pattern: int

    def to_dict(self) -> dict:
        return asdict(self)


class TransactionGenerator:
    """Generates synthetic real-time transactions matching the PaySim schema.

    This does not draw from the historical PaySim CSV (that stays offline, for
    training/evaluation). It samples new, independent transactions with the
    same fields and roughly the same type distribution, plus an occasional
    injected suspicious pattern (account-draining TRANSFER/CASH_OUT to a
    reused "mule" destination) for downstream fraud-scoring demos.
    """

    def __init__(self, seed: int = 42, suspicious_rate: float = 0.02) -> None:
        if not 0.0 <= suspicious_rate <= 1.0:
            raise ValueError("suspicious_rate must be between 0 and 1")
        import random

        self._rng = random.Random(seed)
        self.suspicious_rate = suspicious_rate
        self._event_index = 0
        self._mule_accounts = [self._new_account_id("C") for _ in range(MULE_POOL_SIZE)]

    def _new_account_id(self, prefix: str) -> str:
        return f"{prefix}{self._rng.randrange(10**9, 10**10)}"

    def _current_step(self) -> int:
        return (self._event_index % STEP_RANGE) + 1

    def _sample_amount(self) -> float:
        # PaySim amounts are heavily right-skewed; a lognormal draw approximates that shape.
        return round(min(self._rng.lognormvariate(9.0, 1.8), 9_999_999.99), 2)

    def _sample_type(self) -> str:
        return self._rng.choices(TRANSACTION_TYPES, weights=TRANSACTION_TYPE_WEIGHTS, k=1)[0]

    def _generate_normal(self) -> SyntheticTransaction:
        transaction_type = self._sample_type()
        amount = self._sample_amount()

        name_orig = self._new_account_id("C")
        old_balance_orig = round(self._rng.uniform(amount, amount * 5 + 1000), 2)
        if transaction_type == "CASH_IN":
            new_balance_orig = round(old_balance_orig + amount, 2)
        else:
            new_balance_orig = round(max(old_balance_orig - amount, 0.0), 2)

        if transaction_type == "PAYMENT":
            name_dest = self._new_account_id("M")
            old_balance_dest = 0.0
            new_balance_dest = 0.0
        else:
            name_dest = self._new_account_id("C")
            old_balance_dest = round(self._rng.uniform(0, 50_000), 2)
            if transaction_type == "CASH_OUT":
                new_balance_dest = old_balance_dest
            else:
                new_balance_dest = round(old_balance_dest + amount, 2)

        is_flagged_fraud = int(transaction_type == "TRANSFER" and amount > FLAGGED_FRAUD_AMOUNT_THRESHOLD)

        return SyntheticTransaction(
            transaction_id=str(uuid.UUID(int=self._rng.getrandbits(128))),
            step=self._current_step(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            transaction_type=transaction_type,
            amount=amount,
            name_orig=name_orig,
            old_balance_orig=old_balance_orig,
            new_balance_orig=new_balance_orig,
            name_dest=name_dest,
            old_balance_dest=old_balance_dest,
            new_balance_dest=new_balance_dest,
            is_flagged_fraud=is_flagged_fraud,
            is_suspicious_pattern=0,
        )

    def _generate_suspicious(self) -> SyntheticTransaction:
        # Mirrors the PaySim fraud pattern from graph_report.md: a full-balance
        # TRANSFER or CASH_OUT that drains the origin account into a reused
        # "mule" destination account.
        transaction_type = self._rng.choice(FRAUD_CAPABLE_TYPES)
        old_balance_orig = round(self._rng.uniform(50_000, 2_000_000), 2)
        amount = old_balance_orig
        name_dest = self._rng.choice(self._mule_accounts)
        is_flagged_fraud = int(transaction_type == "TRANSFER" and amount > FLAGGED_FRAUD_AMOUNT_THRESHOLD)

        return SyntheticTransaction(
            transaction_id=str(uuid.UUID(int=self._rng.getrandbits(128))),
            step=self._current_step(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            transaction_type=transaction_type,
            amount=amount,
            name_orig=self._new_account_id("C"),
            old_balance_orig=old_balance_orig,
            new_balance_orig=0.0,
            name_dest=name_dest,
            old_balance_dest=round(self._rng.uniform(0, 10_000), 2),
            new_balance_dest=round(self._rng.uniform(0, 10_000), 2),
            is_flagged_fraud=is_flagged_fraud,
            is_suspicious_pattern=1,
        )

    def generate_one(self) -> SyntheticTransaction:
        self._event_index += 1
        if self._rng.random() < self.suspicious_rate:
            return self._generate_suspicious()
        return self._generate_normal()

    def generate(self, count: int) -> Iterator[SyntheticTransaction]:
        for _ in range(count):
            yield self.generate_one()

    def stream(self, rate: float, count: int | None = None) -> Iterator[SyntheticTransaction]:
        """Yield transactions paced at `rate` events/second. `count=None` runs until interrupted."""
        if rate <= 0:
            raise ValueError("rate must be positive")
        interval = 1.0 / rate
        produced = 0
        next_tick = time.monotonic()
        while count is None or produced < count:
            transaction = self.generate_one()
            yield transaction
            produced += 1
            next_tick += interval
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
