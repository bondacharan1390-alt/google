"""Typed Phase 6 retail adapters backed by clearly labelled local fixtures.

No adapter in this module opens a database or performs a consequential write.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from app.swarm import ActionKind, AgentRole, Principal, SwarmCoordinator, TaskStatus, register_specialist_agents


class Product(BaseModel):
    product_id: str
    sku: str
    brand: str
    name: str
    category: str
    description: str
    unit_price: Decimal = Field(ge=0)
    currency: str = "INR"
    is_active: bool = True


class SearchRequest(BaseModel):
    q: str | None = Field(default=None, max_length=100)
    category: str | None = Field(default=None, max_length=50)
    brand: str | None = Field(default=None, max_length=50)
    min_price: Decimal | None = Field(default=None, ge=0)
    max_price: Decimal | None = Field(default=None, ge=0)


class DeferredOperationResult(BaseModel):
    operation: str
    status: str = "DEFERRED"
    executed: bool = False
    message: str = "Consequential execution is deferred to Phase 7."


class RetailBackend(Protocol):
    def search_products(self, request: SearchRequest) -> list[Product]: ...
    def get_product(self, sku: str) -> Product | None: ...
    def get_inventory(self, sku: str) -> Mapping[str, Any] | None: ...
    def get_store_info(self) -> Mapping[str, Any]: ...


class FixtureRetailBackend:
    """Deterministic test fixtures, not production catalog or inventory data."""

    data_source = "TEST_FIXTURE"

    def __init__(self) -> None:
        self.products = [
            Product(
                product_id="fixture-prod-1",
                sku="SAM-S25-256",
                brand="Samsung",
                name="Samsung Galaxy S25",
                category="smartphone",
                description="Fixture product for local API validation.",
                unit_price=Decimal("84999"),
            ),
            Product(
                product_id="fixture-prod-2",
                sku="ONEPLUS-13-256",
                brand="OnePlus",
                name="OnePlus 13",
                category="smartphone",
                description="Fixture product for local API validation.",
                unit_price=Decimal("69999"),
            ),
        ]
        self.inventory = {
            product.sku: {"sku": product.sku, "available": True, "quantity": 5, "data_source": self.data_source}
            for product in self.products
        }

    def search_products(self, request: SearchRequest) -> list[Product]:
        query = request.q.lower().strip() if request.q else None
        return [
            product for product in self.products
            if product.is_active
            and (not query or query in f"{product.name} {product.brand} {product.sku}".lower())
            and (not request.category or product.category.lower() == request.category.lower())
            and (not request.brand or product.brand.lower() == request.brand.lower())
            and (request.min_price is None or product.unit_price >= request.min_price)
            and (request.max_price is None or product.unit_price <= request.max_price)
        ]

    def get_product(self, sku: str) -> Product | None:
        return next((product for product in self.products if product.sku.lower() == sku.lower()), None)

    def get_inventory(self, sku: str) -> Mapping[str, Any] | None:
        return self.inventory.get(sku.upper())

    def get_store_info(self) -> Mapping[str, Any]:
        return {
            "name": "CHARAN AI Fixture Store",
            "support_language": ["te", "en", "te-en"],
            "hours": "Fixture data only",
            "data_source": self.data_source,
        }


class RetailSwarmGateway:
    """Routes retail catalog reads through RetailAgent and SwarmCoordinator."""

    def __init__(self, backend: RetailBackend | None = None) -> None:
        self.backend = backend or FixtureRetailBackend()
        self.coordinator = SwarmCoordinator()
        register_specialist_agents(
            self.coordinator,
            retail_tools={
                "CatalogService.search_products": self._search_tool,
                "CatalogService.get_product_details": self._details_tool,
                "CatalogService.compare_products": self._compare_tool,
                "StorePolicyService.get_policies": self._store_tool,
            },
        )

    async def _search_tool(self, payload: Mapping[str, Any], principal: Principal) -> Mapping[str, Any]:
        request = SearchRequest.model_validate(payload)
        return {"products": [product.model_dump(mode="json") for product in self.backend.search_products(request)]}

    async def _details_tool(self, payload: Mapping[str, Any], principal: Principal) -> Mapping[str, Any]:
        product = self.backend.get_product(str(payload.get("sku", "")))
        return {"products": [product.model_dump(mode="json")] if product else []}

    async def _compare_tool(self, payload: Mapping[str, Any], principal: Principal) -> Mapping[str, Any]:
        products = [self.backend.get_product(str(sku)) for sku in payload.get("skus", [])]
        return {"products": [product.model_dump(mode="json") for product in products if product]}

    async def _store_tool(self, payload: Mapping[str, Any], principal: Principal) -> Mapping[str, Any]:
        return dict(self.backend.get_store_info())

    async def search(self, principal: Principal, request: SearchRequest) -> Mapping[str, Any]:
        result = await self.coordinator.dispatch_task(
            conversation_id="api-retail-search",
            assigned_agent=AgentRole.RETAIL,
            action_kind=ActionKind.READ,
            tool_name="CatalogService.search_products",
            principal=principal,
            payload=request.model_dump(exclude_none=True, mode="json"),
            turn_id=f"search:{uuid4()}",
        )
        return self._result(result)

    async def details(self, principal: Principal, sku: str) -> Mapping[str, Any]:
        result = await self.coordinator.dispatch_task(
            conversation_id="api-retail-details",
            assigned_agent=AgentRole.RETAIL,
            action_kind=ActionKind.READ,
            tool_name="CatalogService.get_product_details",
            principal=principal,
            payload={"sku": sku},
            turn_id=f"details:{uuid4()}",
        )
        return self._result(result)

    @staticmethod
    def _result(result: Any) -> Mapping[str, Any]:
        if result.status not in {TaskStatus.COMPLETED, TaskStatus.AWAITING_CONFIRMATION}:
            raise RetailBackendError(result.error.code if result.error else "RETAIL_READ_FAILED", result.summary)
        return {"data_source": "TEST_FIXTURE", "data": result.data}

    def inventory(self, principal: Principal, sku: str) -> Mapping[str, Any]:
        record = self.backend.get_inventory(sku)
        if record is None:
            raise RetailBackendError("INVENTORY_NOT_FOUND", "Inventory information is unavailable.")
        return dict(record)

    def store(self, principal: Principal) -> Mapping[str, Any]:
        return dict(self.backend.get_store_info())


class RetailBackendError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class DeferredServiceAdapters:
    """Typed placeholders; no cart/order/reservation/support/handoff writes."""

    def prepare_cart(self, principal: Principal, payload: Mapping[str, Any]) -> DeferredOperationResult:
        return DeferredOperationResult(operation="cart.prepare")

    def prepare_reservation(self, principal: Principal, payload: Mapping[str, Any]) -> DeferredOperationResult:
        return DeferredOperationResult(operation="reservation.prepare")

    def prepare_order(self, principal: Principal, payload: Mapping[str, Any]) -> DeferredOperationResult:
        return DeferredOperationResult(operation="order.prepare")

    def prepare_support_ticket(self, principal: Principal, payload: Mapping[str, Any]) -> DeferredOperationResult:
        return DeferredOperationResult(operation="support_ticket.prepare")

    def prepare_handoff(self, principal: Principal, payload: Mapping[str, Any]) -> DeferredOperationResult:
        return DeferredOperationResult(operation="handoff.prepare")
