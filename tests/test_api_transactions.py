from neo4j.exceptions import ServiceUnavailable

from fraud_graph.api import dependencies as deps
from fraud_graph.api.services import transaction_service


def _wire(api_app) -> None:
    api_app.dependency_overrides[deps.get_neo4j_driver] = lambda: object()


def test_get_transaction_returns_detail(api_app, client, monkeypatch) -> None:
    monkeypatch.setattr(
        transaction_service,
        "get_transaction",
        lambda driver, transaction_id: {
            "transaction_id": transaction_id,
            "from_account": "C1",
            "to_account": "C2",
            "transaction_type": "TRANSFER",
            "amount": 500.0,
            "step": 10,
            "is_flagged_fraud": False,
            "ingested_at": "2026-08-22T00:00:00+00:00",
        },
    )
    _wire(api_app)

    response = client.get("/transactions/tx-1")
    assert response.status_code == 200
    assert response.json()["from_account"] == "C1"


def test_get_transaction_returns_404_when_missing(api_app, client, monkeypatch) -> None:
    def _missing(driver, transaction_id):
        raise KeyError(f"no transaction with id {transaction_id!r}")

    monkeypatch.setattr(transaction_service, "get_transaction", _missing)
    _wire(api_app)

    response = client.get("/transactions/does-not-exist")
    assert response.status_code == 404


def test_get_transaction_returns_503_when_neo4j_unreachable(api_app, client, monkeypatch) -> None:
    def _down(driver, transaction_id):
        raise ServiceUnavailable("connection refused")

    monkeypatch.setattr(transaction_service, "get_transaction", _down)
    _wire(api_app)

    response = client.get("/transactions/tx-1")
    assert response.status_code == 503


def test_get_transaction_returns_500_on_unexpected_error(api_app, client, monkeypatch) -> None:
    def _boom(driver, transaction_id):
        raise RuntimeError("something unexpected")

    monkeypatch.setattr(transaction_service, "get_transaction", _boom)
    _wire(api_app)

    response = client.get("/transactions/tx-1")
    assert response.status_code == 500
    assert response.json()["detail"] == "internal server error"
