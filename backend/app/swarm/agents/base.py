"""Shared, framework-independent specialist-agent primitives."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol

from app.swarm.contracts import (
    AgentResult,
    AgentRole,
    Principal,
    SwarmError,
    SwarmMessage,
    SwarmTask,
    TaskStatus,
)


class ApprovedTool(Protocol):
    def __call__(self, payload: Mapping[str, Any], principal: Principal) -> Any: ...


Tool = Callable[[Mapping[str, Any], Principal], Any]


async def call_tool(tool: Tool, payload: Mapping[str, Any], principal: Principal) -> Any:
    """Invoke an injected backend service adapter; never opens a DB connection."""
    value = tool(payload, principal)
    return await value if inspect.isawaitable(value) else value


def result(
    task: SwarmTask,
    summary: str,
    *,
    status: TaskStatus = TaskStatus.COMPLETED,
    data: dict[str, Any] | None = None,
    error: SwarmError | None = None,
    **kwargs: Any,
) -> AgentResult:
    return AgentResult(
        task_id=task.task_id,
        agent=task.assigned_agent,
        status=status,
        summary=summary,
        data=data or {},
        error=error,
        **kwargs,
    )


def failure(task: SwarmTask, code: str, message: str) -> AgentResult:
    return result(
        task,
        message,
        status=TaskStatus.FAILED,
        error=SwarmError(code=code, message=message),
    )


class SpecialistAgent:
    """Base callable used as an AgentSpec handler."""

    role: AgentRole

    def __init__(self, tools: Mapping[str, Tool] | None = None) -> None:
        self.tools = dict(tools or {})

    async def __call__(
        self, task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        if task.tool_name not in self.tools:
            return failure(task, "TOOL_NOT_ALLOWED", f"Tool {task.tool_name!r} is not approved.")
        try:
            return await self.handle(task, message, principal)
        except Exception as exc:  # coordinator owns timeout/retry policy
            return failure(task, "AGENT_EXECUTION_ERROR", f"{self.role.value} failed: {exc}")

    async def handle(
        self, task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        raise NotImplementedError
