from neo4j.exceptions import ServiceUnavailable

from fraud_graph.api import dependencies as deps


class _FakeStore:
    def list_cases(self, state=None):
        return []


class _FakeDriver:
    def verify_connectivity(self) -> None:
        return None


class _BrokenDriver:
    def verify_connectivity(self) -> None:
        raise ServiceUnavailable("connection refused")


def test_health_ok_when_all_dependencies_reachable(api_app, client) -> None:
    api_app.dependency_overrides[deps.get_model] = lambda: object()
    api_app.dependency_overrides[deps.get_neo4j_driver] = lambda: _FakeDriver()
    api_app.dependency_overrides[deps.get_review_store] = lambda: _FakeStore()

    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["checks"] == {"model": "ok", "neo4j": "ok", "review_store": "ok"}


def test_health_degraded_when_neo4j_unreachable(api_app, client) -> None:
    api_app.dependency_overrides[deps.get_model] = lambda: object()
    api_app.dependency_overrides[deps.get_neo4j_driver] = lambda: _BrokenDriver()
    api_app.dependency_overrides[deps.get_review_store] = lambda: _FakeStore()

    response = client.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["checks"]["neo4j"].startswith("unavailable")
