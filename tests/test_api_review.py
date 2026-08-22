import pytest

from fraud_graph.api import dependencies as deps
from fraud_graph.review import new_case
from fraud_graph.review_store import ReviewStore

from conftest import make_transaction


@pytest.fixture
def review_store(tmp_path):
    store = ReviewStore(tmp_path / "review.sqlite3")
    yield store
    store.close()


def _seed_high_risk_case(store: ReviewStore, transaction_id: str = "tx-1", probability: float = 0.9):
    case = new_case(
        make_transaction(transaction_id=transaction_id),
        fraud_probability=probability,
        risk_category="HIGH",
        graph_signals={"orig_out_degree": 2},
        model_signals={"top_features": [("amount", 0.5)]},
    )
    return store.create_case(case)


def _wire(api_app, store: ReviewStore) -> None:
    api_app.dependency_overrides[deps.get_review_store] = lambda: store


def test_list_cases_returns_seeded_case(api_app, client, review_store) -> None:
    _seed_high_risk_case(review_store)
    _wire(api_app, review_store)

    response = client.get("/review/cases")
    assert response.status_code == 200
    cases = response.json()
    assert len(cases) == 1
    assert cases[0]["case_id"] == "tx-1"
    assert cases[0]["state"] == "HUMAN_REVIEW"


def test_get_case_by_id(api_app, client, review_store) -> None:
    _seed_high_risk_case(review_store)
    _wire(api_app, review_store)

    response = client.get("/review/cases/tx-1")
    assert response.status_code == 200
    assert response.json()["fraud_probability"] == 0.9


def test_get_case_returns_404_when_missing(api_app, client, review_store) -> None:
    _wire(api_app, review_store)
    response = client.get("/review/cases/does-not-exist")
    assert response.status_code == 404


def test_decide_case_approves_and_returns_updated_case(api_app, client, review_store) -> None:
    _seed_high_risk_case(review_store)
    _wire(api_app, review_store)

    response = client.post(
        "/review/cases/tx-1/decision",
        json={"decision": "APPROVED", "reviewer_id": "alice", "notes": "verified with customer"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["state"] == "APPROVED"
    assert body["reviewer_id"] == "alice"


def test_decide_case_twice_returns_400(api_app, client, review_store) -> None:
    _seed_high_risk_case(review_store)
    _wire(api_app, review_store)

    client.post("/review/cases/tx-1/decision", json={"decision": "APPROVED", "reviewer_id": "alice"})
    response = client.post("/review/cases/tx-1/decision", json={"decision": "REJECTED", "reviewer_id": "bob"})
    assert response.status_code == 400


def test_decide_case_rejects_empty_reviewer_id(api_app, client, review_store) -> None:
    _seed_high_risk_case(review_store)
    _wire(api_app, review_store)

    response = client.post("/review/cases/tx-1/decision", json={"decision": "APPROVED", "reviewer_id": ""})
    assert response.status_code == 422


def test_decide_case_rejects_whitespace_only_reviewer_id(api_app, client, review_store) -> None:
    _seed_high_risk_case(review_store)
    _wire(api_app, review_store)

    response = client.post("/review/cases/tx-1/decision", json={"decision": "APPROVED", "reviewer_id": "   "})
    assert response.status_code == 400


def test_audit_log_records_routing_and_decision(api_app, client, review_store) -> None:
    _seed_high_risk_case(review_store)
    _wire(api_app, review_store)

    client.post("/review/cases/tx-1/decision", json={"decision": "APPROVED", "reviewer_id": "alice"})
    response = client.get("/review/cases/tx-1/audit")
    assert response.status_code == 200
    to_states = [entry["to_state"] for entry in response.json()]
    assert to_states == ["HIGH_RISK", "HUMAN_REVIEW", "APPROVED"]


def test_alerts_lists_human_review_cases(api_app, client, review_store) -> None:
    _seed_high_risk_case(review_store)
    _wire(api_app, review_store)

    response = client.get("/alerts")
    assert response.status_code == 200
    alerts = response.json()
    assert len(alerts) == 1
    assert alerts[0]["case_id"] == "tx-1"
    assert alerts[0]["state"] == "HUMAN_REVIEW"


def test_alerts_empty_after_case_decided(api_app, client, review_store) -> None:
    _seed_high_risk_case(review_store)
    _wire(api_app, review_store)

    client.post("/review/cases/tx-1/decision", json={"decision": "APPROVED", "reviewer_id": "alice"})
    response = client.get("/alerts")
    assert response.status_code == 200
    assert response.json() == []
