"""Inventory validation and two-phase transaction preparation."""

from __future__ import annotations

from typing import Any

from app.swarm.agents.base import SpecialistAgent, call_tool, failure, result
from app.swarm.contracts import AgentRole, SwarmMessage, SwarmTask, TaskStatus, TxVerificationResult


class InventoryOrderAgent(SpecialistAgent):
    role = AgentRole.INVENTORY_ORDER

    def __init__(self, tools=None) -> None:
        super().__init__(tools)
        self._completed_idempotency_keys: set[str] = set()

    async def handle(self, task: SwarmTask, message: SwarmMessage, principal: Any):
        payload = dict(message.payload)
        if task.action_kind.value == "COMMIT_WRITE":
            if not payload.get("confirmation_id") or not payload.get("idempotency_key", task.idempotency_key):
                return failure(task, "CONFIRMATION_REQUIRED", "An approved confirmation and idempotency key are required.")
            if task.idempotency_key in self._completed_idempotency_keys:
                return failure(task, "DUPLICATE_TRANSACTION", "This transaction was already processed.")
            commit_payload = {**payload, "_conversation_id": task.conversation_id, "_idempotency_key": task.idempotency_key}
            data = await call_tool(self.tools[task.tool_name], commit_payload, principal)
            self._completed_idempotency_keys.add(task.idempotency_key)
            return result(task, "Transaction committed from trusted backend result.", data=data if isinstance(data, dict) else {}, tx_verification_result=TxVerificationResult.VERIFIED_COMMIT)
        items = payload.get("items", [])
        if not isinstance(items, list) or not items:
            return failure(task, "MISSING_PRODUCT", "A product and quantity are required.")
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("quantity"), int) or item["quantity"] <= 0:
                return failure(task, "INVALID_QUANTITY", "Each product quantity must be a positive integer.")
        stock = await call_tool(self.tools["InventoryService.check_stock"], {"items": items}, principal)
        if not isinstance(stock, dict) or stock.get("available") is False:
            return failure(task, "INSUFFICIENT_STOCK", "Requested quantity is not available.")
        prices = await call_tool(self.tools["CatalogService.get_authoritative_prices"], {"items": items}, principal)
        prepared_payload = {
            "items": items,
            "stock": stock,
            "prices": prices,
            "action_type": payload.get("action_type", "ORDER"),
            "_conversation_id": task.conversation_id,
            "_idempotency_key": task.idempotency_key,
        }
        prepared = await call_tool(self.tools["CartOrderService.prepare_transaction"], prepared_payload, principal)
        if not isinstance(prepared, dict) or not prepared.get("confirmation_id"):
            return failure(task, "PREPARE_FAILED", "The backend did not return a prepared transaction.")
        return result(task, "Transaction prepared; explicit confirmation is required.", data=prepared, status=TaskStatus.AWAITING_CONFIRMATION, requires_confirmation=True, prepared_transaction_id=prepared["confirmation_id"], tx_verification_result=TxVerificationResult.PREPARED)
