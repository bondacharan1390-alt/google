from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from app.swarm import (
    ActionKind,
    AgentRole,
    LanguageCode,
    Principal,
    PrincipalRole,
    SwarmCoordinator,
    TaskStatus,
    TxVerificationResult,
    register_specialist_agents,
)
from app.swarm.contracts import PreparedLineItem, PreparedTransaction


def customer() -> Principal:
    return Principal(user_id="cust-1", role=PrincipalRole.CUSTOMER)


def tx() -> PreparedTransaction:
    line = PreparedLineItem(
        product_id="p1", sku="SKU-1", product_name="Samsung S25", quantity=1,
        unit_price=Decimal("100"), line_total=Decimal("100"),
    )
    return PreparedTransaction(
        confirmation_id="cnf-1", conversation_id="conv-1", user_id="cust-1",
        action_type="ORDER", line_items=[line],
        line_items_hash=PreparedTransaction.compute_line_items_hash([line]),
        subtotal=Decimal("100"), tax_amount=Decimal("0"), discount_amount=Decimal("0"),
        total=Decimal("100"), idempotency_key="idem-1",
        created_at=datetime.now(UTC), expires_at=datetime.now(UTC) + timedelta(minutes=5),
        explicitly_confirmed=True,
    )


@pytest.mark.asyncio
async def test_registration_and_language_detection_preserve_mixed_text() -> None:
    coord = SwarmCoordinator()
    register_specialist_agents(coord, language_tools={})
    assert coord.registry.list_roles() == (AgentRole.LANGUAGE, AgentRole.RETAIL, AgentRole.INVENTORY_ORDER, AgentRole.SUPPORT_HANDOFF)
    res = await coord.dispatch_task(
        "conv-1", AgentRole.LANGUAGE, ActionKind.READ,
        "LanguageService.detect_language", customer(),
        {"text": "Samsung S25 price ఎంత? ₹1,299"}, turn_id="lang-1",
    )
    assert res.status == TaskStatus.COMPLETED
    assert res.data["language"] == LanguageCode.TE_EN
    assert "Samsung S25" in res.data["normalized_text"]
    assert "₹1,299" in res.data["prices"]


@pytest.mark.asyncio
async def test_telugu_english_and_unclear_input() -> None:
    coord = SwarmCoordinator()
    register_specialist_agents(coord, language_tools={})
    for turn, text, expected in [("te", "ధర ఎంత", LanguageCode.TE), ("en", "what price", LanguageCode.EN)]:
        res = await coord.dispatch_task("conv-lang", AgentRole.LANGUAGE, ActionKind.READ, "LanguageService.detect_language", customer(), {"text": text}, turn_id=turn)
        assert res.data["language"] == expected
    unclear = await coord.dispatch_task("conv-lang", AgentRole.LANGUAGE, ActionKind.READ, "LanguageService.detect_language", customer(), {"text": ""}, turn_id="unclear")
    assert unclear.error and unclear.error.code == "UNCLEAR_INPUT"


@pytest.mark.asyncio
async def test_retail_delegates_and_filters_backend_data() -> None:
    seen = []
    async def search(payload, principal):
        seen.append(payload)
        return {"products": [
            {"sku": "A", "brand": "Acme", "category": "phone", "unit_price": 100, "name": "A"},
            {"sku": "B", "brand": "Other", "category": "phone", "unit_price": 50, "name": "B"},
        ]}
    coord = SwarmCoordinator()
    register_specialist_agents(coord, retail_tools={"CatalogService.search_products": search})
    res = await coord.dispatch_task("conv-retail", AgentRole.RETAIL, ActionKind.READ, "CatalogService.search_products", customer(), {"brand": "Acme", "max_price": 150}, turn_id="retail")
    assert res.data["products"] == [{"sku": "A", "brand": "Acme", "category": "phone", "unit_price": 100, "name": "A"}]
    assert seen == [{"brand": "Acme", "max_price": 150}]


@pytest.mark.asyncio
async def test_inventory_validates_stock_prepares_and_rejects_unconfirmed_commit() -> None:
    calls = []
    async def stock(payload, principal): calls.append("stock"); return {"available": True}
    async def prices(payload, principal): calls.append("prices"); return {"SKU-1": "100"}
    async def prepare(payload, principal): calls.append("prepare"); return {"confirmation_id": "cnf-1", "total": "100"}
    async def commit(payload, principal): calls.append("commit"); return {"order_id": "ord-1"}
    tools = {
        "InventoryService.check_stock": stock,
        "CatalogService.get_authoritative_prices": prices,
        "CartOrderService.prepare_transaction": prepare,
        "CartOrderService.commit_prepared_transaction": commit,
    }
    coord = SwarmCoordinator()
    register_specialist_agents(coord, inventory_tools=tools)
    items = [{"sku": "SKU-1", "quantity": 1}]
    prepared = await coord.dispatch_task("conv-1", AgentRole.INVENTORY_ORDER, ActionKind.PREPARE_WRITE, "CartOrderService.prepare_transaction", customer(), {"items": items}, turn_id="prepare")
    assert prepared.status == TaskStatus.AWAITING_CONFIRMATION
    assert prepared.requires_confirmation and prepared.prepared_transaction_id == "cnf-1"
    blocked = await coord.dispatch_task("conv-1", AgentRole.INVENTORY_ORDER, ActionKind.COMMIT_WRITE, "CartOrderService.commit_prepared_transaction", customer(), {"confirmation_id": "cnf-1"}, prepared_transaction=tx().model_copy(update={"explicitly_confirmed": False}), turn_id="blocked")
    assert blocked.error and blocked.error.code == "EXPLICIT_CONFIRMATION_REQUIRED"
    assert "commit" not in calls
    confirmed = await coord.dispatch_task("conv-1", AgentRole.INVENTORY_ORDER, ActionKind.COMMIT_WRITE, "CartOrderService.commit_prepared_transaction", customer(), {"confirmation_id": "cnf-1"}, idempotency_key="idem-commit", prepared_transaction=tx(), turn_id="confirmed")
    assert confirmed.tx_verification_result == TxVerificationResult.VERIFIED_COMMIT
    assert confirmed.data["order_id"] == "ord-1"


@pytest.mark.asyncio
async def test_duplicate_commit_is_prevented_across_turns() -> None:
    async def commit(payload, principal): return {"order_id": "ord-1"}
    coord = SwarmCoordinator()
    register_specialist_agents(coord, inventory_tools={"CartOrderService.commit_prepared_transaction": commit})
    kwargs = dict(conversation_id="conv-dup", assigned_agent=AgentRole.INVENTORY_ORDER, action_kind=ActionKind.COMMIT_WRITE, tool_name="CartOrderService.commit_prepared_transaction", principal=customer(), payload={"confirmation_id": "cnf-1"}, idempotency_key="idem-dup", prepared_transaction=tx().model_copy(update={"conversation_id": "conv-dup"}))
    first = await coord.dispatch_task(**kwargs, turn_id="one")
    second = await coord.dispatch_task(**kwargs, turn_id="two")
    assert first.status == TaskStatus.COMPLETED
    assert second.error and second.error.code == "DUPLICATE_TRANSACTION"


@pytest.mark.asyncio
async def test_support_ticket_and_handoff_preserve_ids_and_truthful_status() -> None:
    async def create_ticket(payload, principal): return {"ticket_id": "tkt-1", "status": "CREATED"}
    async def request_handoff(payload, principal): return {"handoff_id": "hnd-1", "handoff_status": "REQUESTED"}
    coord = SwarmCoordinator()
    register_specialist_agents(coord, support_tools={"TicketService.create_ticket": create_ticket, "HandoffService.request_handoff": request_handoff})
    ticket = await coord.dispatch_task("conv-support", AgentRole.SUPPORT_HANDOFF, ActionKind.COMMIT_WRITE, "TicketService.create_ticket", customer(), {"summary": "Order is late"}, turn_id="ticket")
    assert ticket.data["ticket_id"] == "tkt-1" and ticket.data["conversation_id"] == "conv-support"
    handoff = await coord.dispatch_task("conv-support", AgentRole.SUPPORT_HANDOFF, ActionKind.COMMIT_WRITE, "HandoffService.request_handoff", customer(), {"summary": "Need a human", "reason": "requested"}, turn_id="handoff")
    assert handoff.handoff_id == "hnd-1" and handoff.data["handoff_status"] == "REQUESTED"


@pytest.mark.asyncio
async def test_unknown_tool_and_unauthorized_tool_are_rejected() -> None:
    coord = SwarmCoordinator()
    register_specialist_agents(coord, retail_tools={"CatalogService.search_products": lambda p, u: []})
    unknown = await coord.dispatch_task("conv-sec", AgentRole.RETAIL, ActionKind.READ, "InventoryService.check_stock", customer(), {}, turn_id="unknown")
    assert unknown.error and unknown.error.code == "TOOL_NOT_ALLOWED"
    write = await coord.dispatch_task("conv-sec", AgentRole.RETAIL, ActionKind.COMMIT_WRITE, "CatalogService.search_products", customer(), {}, turn_id="write")
    assert write.error and write.error.code == "PERMISSION_DENIED"


def test_agents_have_no_database_access_or_schema_changes() -> None:
    from pathlib import Path
    root = Path(__file__).parents[1] / "app" / "swarm" / "agents"
    source = "\n".join(p.read_text(encoding="utf-8") for p in root.glob("*.py"))
    assert "sqlalchemy" not in source.lower()
    assert "from app.db" not in source
