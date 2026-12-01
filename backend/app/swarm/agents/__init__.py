"""The four Phase 3 specialist agents and registry wiring."""

from __future__ import annotations

from typing import Any, Mapping

from app.swarm.contracts import AgentRole
from app.swarm.coordinator import SwarmCoordinator
from app.swarm.agents.base import Tool
from app.swarm.agents.inventory_order_agent import InventoryOrderAgent
from app.swarm.agents.language_agent import LanguageAgent
from app.swarm.agents.retail_agent import RetailAgent
from app.swarm.agents.support_handoff_agent import SupportHandoffAgent


def register_specialist_agents(
    coordinator: SwarmCoordinator,
    *,
    language_tools: Mapping[str, Tool] | None = None,
    retail_tools: Mapping[str, Tool] | None = None,
    inventory_tools: Mapping[str, Tool] | None = None,
    support_tools: Mapping[str, Tool] | None = None,
) -> dict[AgentRole, Any]:
    """Instantiate and register exactly the four permitted specialist roles."""
    agents = {
        AgentRole.LANGUAGE: LanguageAgent(language_tools),
        AgentRole.RETAIL: RetailAgent(retail_tools),
        AgentRole.INVENTORY_ORDER: InventoryOrderAgent(inventory_tools),
        AgentRole.SUPPORT_HANDOFF: SupportHandoffAgent(support_tools),
    }
    for role, agent in agents.items():
        coordinator.register_agent(role, agent)
    return agents


__all__ = ["InventoryOrderAgent", "LanguageAgent", "RetailAgent", "SupportHandoffAgent", "register_specialist_agents"]
