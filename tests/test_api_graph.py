from fraud_graph import live_graph
from fraud_graph.api import dependencies as deps


def _wire(api_app) -> None:
    api_app.dependency_overrides[deps.get_neo4j_driver] = lambda: object()


def test_get_neighborhood_returns_nodes_edges_and_signals(api_app, client, monkeypatch) -> None:
    monkeypatch.setattr(
        live_graph,
        "fetch_neighborhood",
        lambda driver, account_id, max_hops, limit: {
            "nodes": [account_id, "C2"],
            "edges": [{"from": account_id, "to": "C2", "is_fraud": False}],
        },
    )
    monkeypatch.setattr(
        live_graph,
        "compute_account_graph_signals",
        lambda driver, account_id, max_hops, neighborhood_limit: {"out_degree": 1, "in_degree": 0},
    )
    _wire(api_app)

    response = client.get("/graph/neighborhood/C1")
    assert response.status_code == 200
    body = response.json()
    assert body["account_id"] == "C1"
    assert body["nodes"] == ["C1", "C2"]
    assert body["edges"] == [{"from": "C1", "to": "C2", "is_fraud": False}]
    assert body["signals"] == {"out_degree": 1, "in_degree": 0}


def test_get_neighborhood_rejects_out_of_range_max_hops(api_app, client) -> None:
    _wire(api_app)
    response = client.get("/graph/neighborhood/C1", params={"max_hops": 99})
    assert response.status_code == 422
