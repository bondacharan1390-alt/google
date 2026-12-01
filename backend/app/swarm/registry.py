"""Least-privilege SwarmRegistry for the fixed five-agent CHARAN AI topology."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from app.swarm.contracts import (
    ActionKind,
    AgentHandler,
    AgentRole,
    AgentSpec,
    Principal,
    PrincipalRole,
)


class RegistryError(ValueError):
    """Raised when agent registration violates topology or least-privilege policy."""


class DispatchAuthDecision(BaseModel):
    """Structured authorization decision returned by authorize_dispatch."""

    allowed: bool
    error_code: str | None = None
    reason: str | None = None

    def __bool__(self) -> bool:
        return self.allowed


@dataclass(frozen=True, slots=True)
class RolePolicy:
    """Immutable ceiling policy for a single AgentRole."""

    allowed_actions: frozenset[ActionKind]
    tool_actions: dict[str, ActionKind]

    @property
    def allowed_tools(self) -> frozenset[str]:
        return frozenset(self.tool_actions.keys())


ROLE_POLICIES: dict[AgentRole, RolePolicy] = {
    AgentRole.COORDINATOR: RolePolicy(
        allowed_actions=frozenset({ActionKind.READ}),
        tool_actions={
            "SessionService.get_context": ActionKind.READ,
            "TransactionStatusService.get_by_idempotency_key": ActionKind.READ,
        },
    ),
    AgentRole.LANGUAGE: RolePolicy(
        allowed_actions=frozenset({ActionKind.READ}),
        tool_actions={
            "LanguageService.normalize_utterance": ActionKind.READ,
            "LanguageService.detect_language": ActionKind.READ,
            "LanguageService.extract_entities": ActionKind.READ,
        },
    ),
    AgentRole.RETAIL: RolePolicy(
        allowed_actions=frozenset({ActionKind.READ}),
        tool_actions={
            "CatalogService.search_products": ActionKind.READ,
            "CatalogService.get_product_details": ActionKind.READ,
            "CatalogService.compare_products": ActionKind.READ,
            "StorePolicyService.get_policies": ActionKind.READ,
        },
    ),
    AgentRole.INVENTORY_ORDER: RolePolicy(
        allowed_actions=frozenset(
            {ActionKind.READ, ActionKind.PREPARE_WRITE, ActionKind.COMMIT_WRITE}
        ),
        tool_actions={
            "InventoryService.check_stock": ActionKind.READ,
            "CatalogService.get_authoritative_prices": ActionKind.READ,
            "OrderService.get_order_by_idempotency_key": ActionKind.READ,
            "CartOrderService.prepare_transaction": ActionKind.PREPARE_WRITE,
            "CartOrderService.commit_prepared_transaction": ActionKind.COMMIT_WRITE,
        },
    ),
    AgentRole.SUPPORT_HANDOFF: RolePolicy(
        allowed_actions=frozenset({ActionKind.READ, ActionKind.COMMIT_WRITE}),
        tool_actions={
            "OrderService.get_authorized_order": ActionKind.READ,
            "TicketService.list_user_tickets": ActionKind.READ,
            "HandoffService.get_handoff_status": ActionKind.READ,
            "TicketService.create_ticket": ActionKind.COMMIT_WRITE,
            "HandoffService.request_handoff": ActionKind.COMMIT_WRITE,
            "HandoffService.update_handoff_status": ActionKind.COMMIT_WRITE,
        },
    ),
}

EMPLOYEE_ONLY_TOOLS: frozenset[str] = frozenset({"HandoffService.update_handoff_status"})


class SwarmRegistry:
    """Fixed-topology registry enforcing the 5-agent cap and least-privilege allowlists."""

    MAX_AGENTS: int = 5
    MAX_SPECIALISTS: int = 4

    def __init__(self) -> None:
        self._agents: dict[AgentRole, AgentSpec] = {}

    @staticmethod
    def coerce_role(role: AgentRole | str) -> AgentRole:
        """Convert a role string to AgentRole or reject unknown/custom agent names."""
        if isinstance(role, AgentRole):
            return role
        try:
            return AgentRole(role)
        except ValueError as exc:
            raise RegistryError(
                f"Unknown agent role {role!r}; only the 5 core AgentRole values are permitted."
            ) from exc

    @staticmethod
    def default_actions_for(role: AgentRole) -> frozenset[ActionKind]:
        return ROLE_POLICIES[role].allowed_actions

    @staticmethod
    def default_tools_for(role: AgentRole) -> frozenset[str]:
        return ROLE_POLICIES[role].allowed_tools

    def register(self, spec: AgentSpec) -> AgentSpec:
        """Register an AgentSpec after validating topology limits and least-privilege bounds."""
        role = self.coerce_role(spec.role)

        if role in self._agents:
            raise RegistryError(f"Duplicate registration rejected for role {role.value!r}.")

        if len(self._agents) >= self.MAX_AGENTS:
            raise RegistryError(
                f"Maximum agent limit ({self.MAX_AGENTS}) reached; cannot register {role.value!r}."
            )

        if role != AgentRole.COORDINATOR:
            specialist_count = sum(1 for r in self._agents if r != AgentRole.COORDINATOR)
            if specialist_count >= self.MAX_SPECIALISTS:
                raise RegistryError(
                    f"Maximum specialist agent limit ({self.MAX_SPECIALISTS}) reached."
                )

        policy = ROLE_POLICIES[role]
        disallowed_actions = set(spec.allowed_actions) - set(policy.allowed_actions)
        if disallowed_actions:
            names = ", ".join(sorted(a.value for a in disallowed_actions))
            raise RegistryError(
                f"Role {role.value!r} cannot be granted disallowed actions: {names}."
            )

        disallowed_tools = set(spec.allowed_tools) - set(policy.allowed_tools)
        if disallowed_tools:
            names = ", ".join(sorted(disallowed_tools))
            raise RegistryError(
                f"Role {role.value!r} cannot be granted disallowed tools: {names}."
            )

        normalized = AgentSpec(
            role=role,
            allowed_actions=frozenset(spec.allowed_actions),
            allowed_tools=frozenset(spec.allowed_tools),
            handler=spec.handler,
        )
        self._agents[role] = normalized
        return normalized

    def register_agent(
        self,
        role: AgentRole | str,
        handler: AgentHandler,
        allowed_actions: frozenset[ActionKind] | set[ActionKind] | None = None,
        allowed_tools: frozenset[str] | set[str] | None = None,
    ) -> AgentSpec:
        """Convenience helper to register an agent using role defaults unless narrowed."""
        coerced_role = self.coerce_role(role)
        spec = AgentSpec(
            role=coerced_role,
            allowed_actions=frozenset(
                self.default_actions_for(coerced_role)
                if allowed_actions is None
                else allowed_actions
            ),
            allowed_tools=frozenset(
                self.default_tools_for(coerced_role)
                if allowed_tools is None
                else allowed_tools
            ),
            handler=handler,
        )
        return self.register(spec)

    def get(self, role: AgentRole | str) -> AgentSpec | None:
        """Return the registered AgentSpec for a valid role, or None if unregistered."""
        coerced = self.coerce_role(role)
        return self._agents.get(coerced)

    def list_roles(self) -> tuple[AgentRole, ...]:
        """Return currently registered AgentRole values."""
        return tuple(self._agents.keys())

    def __len__(self) -> int:
        return len(self._agents)

    def authorize_dispatch(
        self,
        agent_role: AgentRole | str,
        action_kind: ActionKind,
        tool_name: str,
        principal: Principal,
    ) -> DispatchAuthDecision:
        """Validate whether principal may invoke tool_name with action_kind on agent_role."""
        try:
            role = self.coerce_role(agent_role)
        except RegistryError as exc:
            return DispatchAuthDecision(
                allowed=False,
                error_code="UNKNOWN_AGENT",
                reason=str(exc),
            )

        spec = self._agents.get(role)
        if spec is None:
            return DispatchAuthDecision(
                allowed=False,
                error_code="AGENT_NOT_REGISTERED",
                reason=f"Agent role {role.value!r} is not registered.",
            )

        if not principal.user_id or not principal.user_id.strip():
            return DispatchAuthDecision(
                allowed=False,
                error_code="UNAUTHENTICATED_PRINCIPAL",
                reason="Principal user_id is required.",
            )

        policy = ROLE_POLICIES[role]
        if action_kind not in policy.allowed_actions or action_kind not in spec.allowed_actions:
            return DispatchAuthDecision(
                allowed=False,
                error_code="PERMISSION_DENIED",
                reason=f"Agent {role.value!r} is not permitted to perform {action_kind.value}.",
            )

        if tool_name not in policy.allowed_tools or tool_name not in spec.allowed_tools:
            return DispatchAuthDecision(
                allowed=False,
                error_code="TOOL_NOT_ALLOWED",
                reason=f"Tool {tool_name!r} is not in allowlist for {role.value!r}.",
            )

        expected_action = policy.tool_actions[tool_name]
        if expected_action != action_kind:
            return DispatchAuthDecision(
                allowed=False,
                error_code="ACTION_TOOL_MISMATCH",
                reason=(
                    f"Tool {tool_name!r} requires action {expected_action.value}, "
                    f"not {action_kind.value}."
                ),
            )

        if tool_name in EMPLOYEE_ONLY_TOOLS and principal.role != PrincipalRole.EMPLOYEE:
            return DispatchAuthDecision(
                allowed=False,
                error_code="RBAC_FORBIDDEN",
                reason=f"Tool {tool_name!r} requires EMPLOYEE role.",
            )

        return DispatchAuthDecision(allowed=True)
