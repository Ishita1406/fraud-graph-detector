import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph.api.app import create_app


def make_transaction(**overrides) -> dict:
    base = {
        "transaction_id": "tx-1",
        "step": 10,
        "transaction_type": "TRANSFER",
        "amount": 9000.0,
        "name_orig": "C1",
        "old_balance_orig": 9000.0,
        "new_balance_orig": 0.0,
        "name_dest": "C2",
        "old_balance_dest": 0.0,
        "new_balance_dest": 9000.0,
        "is_flagged_fraud": 0,
    }
    base.update(overrides)
    return base


@pytest.fixture
def api_app():
    return create_app()


@pytest.fixture
def client(api_app):
    return TestClient(api_app, raise_server_exceptions=False)
