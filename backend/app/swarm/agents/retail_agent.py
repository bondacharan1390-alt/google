"""Read-only catalog delegation and filtering."""

from __future__ import annotations

from typing import Any

from app.swarm.agents.base import SpecialistAgent, call_tool, failure, result
from app.swarm.contracts import AgentRole, SwarmMessage, SwarmTask


class RetailAgent(SpecialistAgent):
    role = AgentRole.RETAIL

    async def handle(self, task: SwarmTask, message: SwarmMessage, principal: Any):
        payload = dict(message.payload)
        raw = await call_tool(self.tools[task.tool_name], payload, principal)
        records = raw.get("products", raw) if isinstance(raw, dict) else raw
        if records is None:
            return failure(task, "MISSING_PRODUCT", "No product information was returned by the catalog.")
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list):
            return failure(task, "INVALID_CATALOG_RESPONSE", "Catalog returned an invalid product response.")
        filters = {k: payload.get(k) for k in ("category", "brand") if payload.get(k) is not None}
        max_price = payload.get("max_price")
        min_price = payload.get("min_price")
        filtered = []
        for item in records:
            if not isinstance(item, dict):
                continue
            if any(str(item.get(k, "")).lower() != str(v).lower() for k, v in filters.items()):
                continue
            try:
                price = float(item.get("unit_price", item.get("price")))
                if max_price is not None and price > float(max_price): continue
                if min_price is not None and price < float(min_price): continue
            except (TypeError, ValueError):
                if max_price is not None or min_price is not None: continue
            filtered.append(item)
        if not filtered:
            return failure(task, "MISSING_PRODUCT", "No matching product information is available.")
        return result(task, f"Returned {len(filtered)} catalog result(s).", data={"products": filtered})
