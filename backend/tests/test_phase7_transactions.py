from __future__ import annotations

import json
from http.client import HTTPConnection

import pytest

from app.retail_backend import FixtureRetailBackend, RetailSwarmGateway
from app.server import ApiApplication, Authenticator, ServerSettings
from app.swarm.contracts import Principal, PrincipalRole
from app.transaction_backend import InMemoryTransactionService, TransactionError, TransactionSwarmGateway


def customer(user_id: str = "phase7-user") -> Principal:
    return Principal(user_id=user_id, role=PrincipalRole.CUSTOMER)


@pytest.mark.asyncio
async def test_order_prepare_uses_authoritative_fixture_price_and_requires_confirmation():
    gateway = TransactionSwarmGateway(InMemoryTransactionService(FixtureRetailBackend()))
    result = await gateway.prepare(customer(), "conv-7", [{"sku": "SAM-S25-256", "quantity": 1, "unit_price": "0"}], "idem-7")
    assert result["requires_confirmation"] is True
    assert result["data"]["total"] == "84999"
    assert result["data"]["explicitly_confirmed"] is False
    assert result["data_source"] == "IN_MEMORY_PHASE7"


@pytest.mark.asyncio
async def test_order_commit_confirms_rechecks_stock_and_verifies_readback():
    service = InMemoryTransactionService()
    gateway = TransactionSwarmGateway(service)
    prepared = await gateway.prepare(customer(), "conv-7", [{"sku": "SAM-S25-256", "quantity": 1}], "idem-commit")
    committed = await gateway.commit(customer(), "conv-7", prepared["prepared_transaction_id"], "idem-commit")
    assert committed["status"] == "COMMITTED"
    assert committed["verification"] == "VERIFIED_COMMIT"
    assert committed["data"]["verification"] == "READ_BACK_VERIFIED"
    assert service.get_inventory("SAM-S25-256")["quantity"] == 4


@pytest.mark.asyncio
async def test_duplicate_commit_is_idempotent_and_does_not_decrement_twice():
    service = InMemoryTransactionService()
    gateway = TransactionSwarmGateway(service)
    prepared = await gateway.prepare(customer(), "conv-7", [{"sku": "ONEPLUS-13-256", "quantity": 1}], "idem-once")
    first = await gateway.commit(customer(), "conv-7", prepared["prepared_transaction_id"], "idem-once")
    # The service is authoritative; the coordinator-side agent rejects a
    # second execution, so the durable-idempotency path is checked directly.
    second = service.commit_prepared_transaction({"confirmation_id": prepared["prepared_transaction_id"], "_idempotency_key": "idem-once"}, customer())
    assert first["data"]["id"] == second["id"]
    assert service.get_inventory("ONEPLUS-13-256")["quantity"] == 4


def test_ownership_and_confirmation_guards():
    service = InMemoryTransactionService()
    gateway = TransactionSwarmGateway(service)
    import asyncio
    prepared = asyncio.run(gateway.prepare(customer("owner"), "conv-owner", [{"sku": "SAM-S25-256", "quantity": 1}], "idem-owner"))
    with pytest.raises(TransactionError) as exc:
        service.confirm(prepared["prepared_transaction_id"], customer("other"))
    assert exc.value.code == "TRANSACTION_NOT_FOUND"


@pytest.mark.asyncio
async def test_reservation_workflow_is_separate_from_order_and_uses_same_safety_gates():
    service = InMemoryTransactionService()
    gateway = TransactionSwarmGateway(service)
    prepared = await gateway.prepare(customer(), "conv-res", [{"sku": "SAM-S25-256", "quantity": 1}], "idem-res", "RESERVATION")
    result = await gateway.commit(customer(), "conv-res", prepared["prepared_transaction_id"], "idem-res")
    assert result["data"]["id"].startswith("res-")
    assert "idem-res" in service._reservations


def test_cart_creation_is_in_memory_and_not_an_order():
    service = InMemoryTransactionService()
    cart = service.create_cart({"items": [{"sku": "SAM-S25-256", "quantity": 2}]}, customer())
    assert cart.status == "ACTIVE"
    assert cart.cart_id.startswith("cart-")
    assert not service._orders


def test_phase7_http_prepare_commit_requires_explicit_confirmation():
    app = ApiApplication(
        settings=ServerSettings(port=0, auth_token="phase7-token"),
        gateway=RetailSwarmGateway(FixtureRetailBackend()),
        authenticator=Authenticator("phase7-token", customer()),
        transactions=TransactionSwarmGateway(),
    )
    server = app.make_server(port=0)
    import threading
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def call(path, body):
            conn = HTTPConnection(server.server_address[0], server.server_address[1], timeout=3)
            conn.request("POST", path, body=json.dumps(body), headers={"Authorization": "Bearer phase7-token", "Content-Type": "application/json"})
            response = conn.getresponse()
            data = json.loads(response.read())
            conn.close()
            return response.status, data

        status, prepared = call("/api/v1/orders/prepare", {"conversation_id": "conv-http", "idempotency_key": "idem-http", "items": [{"sku": "SAM-S25-256", "quantity": 1}]})
        assert status == 200
        confirmation_id = prepared["data"]["confirmation_id"]
        status, blocked = call("/api/v1/orders/commit", {"conversation_id": "conv-http", "confirmation_id": confirmation_id, "idempotency_key": "idem-http", "confirm": False})
        assert status == 409 and blocked["error"]["code"] == "EXPLICIT_CONFIRMATION_REQUIRED"
        status, committed = call("/api/v1/orders/commit", {"conversation_id": "conv-http", "confirmation_id": confirmation_id, "idempotency_key": "idem-http", "confirm": True})
        assert status == 200 and committed["status"] == "COMMITTED"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_no_database_or_payment_integration_in_phase7_module():
    from pathlib import Path
    source = (Path(__file__).parents[1] / "app" / "transaction_backend.py").read_text(encoding="utf-8").lower()
    assert "sqlalchemy" not in source
    assert "payment_service" not in source
