from __future__ import annotations

import json
from http.client import HTTPConnection

import pytest

from app.retail_backend import DeferredServiceAdapters, FixtureRetailBackend, RetailSwarmGateway
from app.server import ApiApplication, Authenticator, ServerSettings
from app.swarm.contracts import Principal, PrincipalRole


@pytest.fixture
def running_server():
    app = ApiApplication(
        settings=ServerSettings(port=0, auth_token="test-token"),
        gateway=RetailSwarmGateway(FixtureRetailBackend()),
        authenticator=Authenticator("test-token", Principal(user_id="test-user", role=PrincipalRole.CUSTOMER)),
    )
    server = app.make_server(port=0)
    import threading
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def request(server, path, token="test-token", origin="http://localhost:3000"):
    connection = HTTPConnection(server.server_address[0], server.server_address[1], timeout=3)
    headers = {"Origin": origin}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    connection.request("GET", path, headers=headers)
    response = connection.getresponse()
    body = json.loads(response.read())
    cors = response.getheader("Access-Control-Allow-Origin")
    connection.close()
    return response.status, body, cors


def test_server_startup_and_health_check(running_server):
    status, body, cors = request(running_server, "/health", token=None)
    assert status == 200
    assert body["status"] == "ok"
    assert body["data_source"] == "TEST_FIXTURE"
    assert cors == "http://localhost:3000"


def test_product_search_and_details_are_read_only(running_server):
    status, body, _ = request(running_server, "/api/v1/products/search?q=Samsung")
    assert status == 200
    assert body["data_source"] == "TEST_FIXTURE"
    assert body["data"]["products"][0]["sku"] == "SAM-S25-256"
    status, body, _ = request(running_server, "/api/v1/products/SAM-S25-256")
    assert status == 200
    assert body["data"]["products"][0]["brand"] == "Samsung"


def test_inventory_and_store_information(running_server):
    status, body, _ = request(running_server, "/api/v1/inventory/SAM-S25-256")
    assert status == 200 and body["data"]["quantity"] == 5
    status, body, _ = request(running_server, "/api/v1/store")
    assert status == 200 and "te" in body["data"]["support_language"]


def test_invalid_request_unauthorized_and_authorization_failure(running_server):
    status, body, _ = request(running_server, "/api/v1/products/search?max_price=-1")
    assert status == 400 and body["error"]["code"] == "INVALID_REQUEST"
    status, body, _ = request(running_server, "/api/v1/store", token=None)
    assert status == 401 and body["error"]["code"] == "UNAUTHORIZED"
    status, body, _ = request(running_server, "/api/v1/store", token="wrong")
    assert status == 401 and body["error"]["code"] == "UNAUTHORIZED"


def test_safe_errors_and_cors_restriction(running_server):
    status, body, cors = request(running_server, "/api/v1/products/UNKNOWN")
    assert status == 404
    assert body["error"]["code"] == "MISSING_PRODUCT"
    status, body, cors = request(running_server, "/missing", origin="https://not-allowed.example")
    assert status == 404 and cors is None
    assert "Authorization" not in json.dumps(body)


def test_deferred_services_never_execute_transactions():
    adapters = DeferredServiceAdapters()
    principal = Principal(user_id="test-user", role=PrincipalRole.CUSTOMER)
    results = [
        adapters.prepare_cart(principal, {}), adapters.prepare_reservation(principal, {}),
        adapters.prepare_order(principal, {}), adapters.prepare_support_ticket(principal, {}),
        adapters.prepare_handoff(principal, {}),
    ]
    assert all(result.executed is False and result.status == "DEFERRED" for result in results)
