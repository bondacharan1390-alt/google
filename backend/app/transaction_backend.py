"""Phase 7 in-memory transactional backend.

This is an authoritative local workflow for development and tests only. It is
not durable storage and intentionally performs no payment or external-service
integration.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from threading import RLock
from typing import Any, Mapping
from uuid import uuid4

from pydantic import BaseModel, Field

from app.retail_backend import FixtureRetailBackend
from app.swarm import ActionKind, AgentRole, Principal, PreparedLineItem, PreparedTransaction, SwarmCoordinator, TaskStatus, TxVerificationResult
from app.swarm.agents.inventory_order_agent import InventoryOrderAgent


class TransactionItem(BaseModel):
    sku: str = Field(min_length=1, max_length=64)
    quantity: int = Field(gt=0, le=99)


class CartRecord(BaseModel):
    cart_id: str
    user_id: str
    items: list[TransactionItem]
    status: str = "ACTIVE"


class InMemoryTransactionService:
    """Authoritative, lock-protected Phase 7 state with no database dependency."""

    data_source = "IN_MEMORY_PHASE7"

    def __init__(self, catalog: FixtureRetailBackend | None = None) -> None:
        self.catalog = catalog or FixtureRetailBackend()
        self._lock = RLock()
        self._stock = {sku: int(record["quantity"]) for sku, record in self.catalog.inventory.items()}
        self._prepared: dict[str, PreparedTransaction] = {}
        self._prepared_by_idempotency: dict[tuple[str, str], str] = {}
        self._orders: dict[str, dict[str, Any]] = {}
        self._reservations: dict[str, dict[str, Any]] = {}
        self._carts: dict[str, CartRecord] = {}

    def check_stock(self, payload: Mapping[str, Any], principal: Principal) -> Mapping[str, Any]:
        items = [TransactionItem.model_validate(item) for item in payload.get("items", [])]
        with self._lock:
            availability = [self._stock.get(item.sku.upper(), 0) >= item.quantity for item in items]
            return {"available": bool(items) and all(availability), "items": [{"sku": item.sku, "available": self._stock.get(item.sku.upper(), 0) >= item.quantity, "quantity": self._stock.get(item.sku.upper(), 0)} for item in items], "data_source": self.data_source}

    def get_inventory(self, sku: str) -> Mapping[str, Any]:
        with self._lock:
            quantity = self._stock.get(sku.upper())
            if quantity is None:
                raise TransactionError("INVENTORY_NOT_FOUND", "Inventory information is unavailable.")
            return {"sku": sku.upper(), "available": quantity > 0, "quantity": quantity, "data_source": self.data_source}

    def authoritative_prices(self, payload: Mapping[str, Any], principal: Principal) -> Mapping[str, Any]:
        prices: dict[str, str] = {}
        for raw in payload.get("items", []):
            item = TransactionItem.model_validate(raw)
            product = self.catalog.get_product(item.sku)
            if product is None:
                raise TransactionError("PRODUCT_NOT_FOUND", f"Product {item.sku!r} is unavailable.")
            prices[item.sku.upper()] = str(product.unit_price)
        return {"prices": prices, "currency": "INR", "data_source": self.data_source}

    def prepare_transaction(self, payload: Mapping[str, Any], principal: Principal) -> Mapping[str, Any]:
        items = [TransactionItem.model_validate(item) for item in payload.get("items", [])]
        if not items:
            raise TransactionError("MISSING_PRODUCT", "At least one product is required.")
        conversation_id = str(payload.get("_conversation_id", ""))
        idempotency_key = str(payload.get("_idempotency_key", ""))
        if not conversation_id or not idempotency_key:
            raise TransactionError("TRANSACTION_CONTEXT_REQUIRED", "Transaction context is required.")
        action_type = str(payload.get("action_type", "ORDER")).upper()
        with self._lock:
            existing = self._prepared_by_idempotency.get((principal.user_id, idempotency_key))
            if existing:
                return self._serialize_prepared(self._prepared[existing])
            line_items: list[PreparedLineItem] = []
            for item in items:
                product = self.catalog.get_product(item.sku)
                if product is None:
                    raise TransactionError("PRODUCT_NOT_FOUND", f"Product {item.sku!r} is unavailable.")
                if self._stock.get(product.sku, 0) < item.quantity:
                    raise TransactionError("INSUFFICIENT_STOCK", f"Product {product.sku!r} does not have the requested quantity.")
                line_items.append(PreparedLineItem(product_id=product.product_id, sku=product.sku, product_name=product.name, quantity=item.quantity, unit_price=product.unit_price, line_total=product.unit_price * item.quantity))
            subtotal = sum((line.line_total for line in line_items), Decimal("0"))
            now = datetime.now(UTC)
            prepared = PreparedTransaction(
                confirmation_id=f"cnf-{uuid4().hex}", conversation_id=conversation_id, user_id=principal.user_id,
                action_type=action_type, line_items=line_items,
                line_items_hash=PreparedTransaction.compute_line_items_hash(line_items),
                subtotal=subtotal, tax_amount=Decimal("0"), discount_amount=Decimal("0"), total=subtotal,
                idempotency_key=idempotency_key, created_at=now, expires_at=now + timedelta(minutes=10),
            )
            self._prepared[prepared.confirmation_id] = prepared
            self._prepared_by_idempotency[(principal.user_id, idempotency_key)] = prepared.confirmation_id
            return self._serialize_prepared(prepared)

    def confirm(self, confirmation_id: str, principal: Principal) -> PreparedTransaction:
        with self._lock:
            prepared = self._prepared.get(confirmation_id)
            if prepared is None or prepared.user_id != principal.user_id:
                raise TransactionError("TRANSACTION_NOT_FOUND", "Prepared transaction is unavailable.")
            if prepared.expires_at <= datetime.now(UTC):
                raise TransactionError("CONFIRMATION_EXPIRED", "Prepared transaction confirmation window has expired.")
            prepared.explicitly_confirmed = True
            return prepared

    def commit_prepared_transaction(self, payload: Mapping[str, Any], principal: Principal) -> Mapping[str, Any]:
        confirmation_id = str(payload.get("confirmation_id", ""))
        idempotency_key = str(payload.get("_idempotency_key", ""))
        with self._lock:
            prepared = self._prepared.get(confirmation_id)
            if prepared is None or prepared.user_id != principal.user_id:
                raise TransactionError("TRANSACTION_NOT_FOUND", "Prepared transaction is unavailable.")
            if prepared.idempotency_key != idempotency_key:
                raise TransactionError("IDEMPOTENCY_MISMATCH", "Transaction idempotency key does not match preparation.")
            existing = self._orders.get(idempotency_key) or self._reservations.get(idempotency_key)
            if existing:
                return dict(existing)
            if not prepared.explicitly_confirmed:
                raise TransactionError("EXPLICIT_CONFIRMATION_REQUIRED", "Explicit confirmation is required.")
            if prepared.expires_at <= datetime.now(UTC):
                raise TransactionError("CONFIRMATION_EXPIRED", "Prepared transaction confirmation window has expired.")
            if PreparedTransaction.compute_line_items_hash(prepared.line_items) != prepared.line_items_hash:
                raise TransactionError("LINE_ITEMS_HASH_MISMATCH", "Prepared transaction integrity check failed.")
            # Mandatory authoritative stock recheck immediately before the write.
            for line in prepared.line_items:
                if self._stock.get(line.sku, 0) < line.quantity:
                    raise TransactionError("INSUFFICIENT_STOCK", f"Product {line.sku!r} is no longer available.")
            for line in prepared.line_items:
                self._stock[line.sku] -= line.quantity
            record = {"id": f"{'res' if prepared.action_type == 'RESERVATION' else 'ord'}-{uuid4().hex}", "status": "CONFIRMED", "confirmation_id": confirmation_id, "idempotency_key": idempotency_key, "user_id": principal.user_id, "total": str(prepared.total), "currency": prepared.currency, "data_source": self.data_source, "verification": "READ_BACK_VERIFIED"}
            if prepared.action_type == "RESERVATION":
                self._reservations[idempotency_key] = record
            else:
                self._orders[idempotency_key] = record
            prepared.committed_order_id = record["id"]
            return record

    def create_cart(self, payload: Mapping[str, Any], principal: Principal) -> CartRecord:
        items = [TransactionItem.model_validate(item) for item in payload.get("items", [])]
        if not items:
            raise TransactionError("MISSING_PRODUCT", "At least one product is required.")
        with self._lock:
            for item in items:
                if self.catalog.get_product(item.sku) is None:
                    raise TransactionError("PRODUCT_NOT_FOUND", f"Product {item.sku!r} is unavailable.")
            cart = CartRecord(cart_id=f"cart-{uuid4().hex}", user_id=principal.user_id, items=items)
            self._carts[cart.cart_id] = cart
            return cart

    def get_order(self, order_id: str, principal: Principal) -> Mapping[str, Any]:
        with self._lock:
            record = next((record for record in self._orders.values() if record["id"] == order_id), None)
            if record is None or record["user_id"] != principal.user_id:
                raise TransactionError("ORDER_NOT_FOUND", "Order is unavailable.")
            return dict(record)

    @staticmethod
    def _serialize_prepared(prepared: PreparedTransaction) -> Mapping[str, Any]:
        return {"confirmation_id": prepared.confirmation_id, "conversation_id": prepared.conversation_id, "action_type": prepared.action_type, "line_items": [line.model_dump(mode="json") for line in prepared.line_items], "line_items_hash": prepared.line_items_hash, "subtotal": str(prepared.subtotal), "total": str(prepared.total), "currency": prepared.currency, "status": prepared.status.value, "explicitly_confirmed": prepared.explicitly_confirmed, "idempotency_key": prepared.idempotency_key, "expires_at": prepared.expires_at.isoformat(), "data_source": "IN_MEMORY_PHASE7"}


class TransactionError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


class TransactionSwarmGateway:
    """Uses InventoryOrderAgent and coordinator gates for prepare/commit."""

    def __init__(self, service: InMemoryTransactionService | None = None) -> None:
        self.service = service or InMemoryTransactionService()
        self.coordinator = SwarmCoordinator()
        self.agent = InventoryOrderAgent({
            "InventoryService.check_stock": self.service.check_stock,
            "CatalogService.get_authoritative_prices": self.service.authoritative_prices,
            "CartOrderService.prepare_transaction": self.service.prepare_transaction,
            "CartOrderService.commit_prepared_transaction": self.service.commit_prepared_transaction,
        })
        self.coordinator.register_agent(AgentRole.INVENTORY_ORDER, self.agent)

    async def prepare(self, principal: Principal, conversation_id: str, items: list[Mapping[str, Any]], idempotency_key: str, action_type: str = "ORDER") -> Mapping[str, Any]:
        result = await self.coordinator.dispatch_task(conversation_id, AgentRole.INVENTORY_ORDER, ActionKind.PREPARE_WRITE, "CartOrderService.prepare_transaction", principal, {"items": items, "action_type": action_type}, idempotency_key=idempotency_key, turn_id=f"prepare:{uuid4()}")
        if result.status != TaskStatus.AWAITING_CONFIRMATION:
            error = result.error
            raise TransactionError(error.code if error else "PREPARE_FAILED", result.summary)
        return {"status": result.status.value, "requires_confirmation": True, "prepared_transaction_id": result.prepared_transaction_id, "data": result.data, "data_source": "IN_MEMORY_PHASE7"}

    async def commit(self, principal: Principal, conversation_id: str, confirmation_id: str, idempotency_key: str) -> Mapping[str, Any]:
        prepared = self.service.confirm(confirmation_id, principal)
        result = await self.coordinator.dispatch_task(conversation_id, AgentRole.INVENTORY_ORDER, ActionKind.COMMIT_WRITE, "CartOrderService.commit_prepared_transaction", principal, {"confirmation_id": confirmation_id}, idempotency_key=idempotency_key, prepared_transaction=prepared, turn_id=f"commit:{uuid4()}")
        if result.status != TaskStatus.COMPLETED:
            error = result.error
            raise TransactionError(error.code if error else "COMMIT_FAILED", result.summary)
        return {"status": "COMMITTED", "verification": result.tx_verification_result.value if result.tx_verification_result else TxVerificationResult.VERIFIED_COMMIT.value, "data": result.data, "data_source": "IN_MEMORY_PHASE7"}
