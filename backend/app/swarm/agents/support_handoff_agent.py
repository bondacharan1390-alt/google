"""Support ticket and human-handoff preparation through approved service tools."""

from __future__ import annotations

from typing import Any

from app.swarm.agents.base import SpecialistAgent, call_tool, failure, result
from app.swarm.contracts import AgentRole, SwarmMessage, SwarmTask, TaskStatus


class SupportHandoffAgent(SpecialistAgent):
    role = AgentRole.SUPPORT_HANDOFF

    async def handle(self, task: SwarmTask, message: SwarmMessage, principal: Any):
        p = dict(message.payload)
        conversation_id = message.conversation_id
        task_id = message.task_id
        summary = str(p.get("summary", p.get("text", "Support request"))).strip()
        if not summary:
            return failure(task, "UNCLEAR_INPUT", "A support request summary is required.")
        data = {"conversation_id": conversation_id, "task_id": task_id, "summary": summary, "reason": p.get("reason", "customer_requested_support")}
        if task.tool_name == "TicketService.create_ticket":
            ticket = await call_tool(self.tools[task.tool_name], data, principal)
            if not isinstance(ticket, dict) or not ticket.get("ticket_id"):
                return failure(task, "TICKET_CREATE_FAILED", "Support ticket creation was not verified.")
            data.update(ticket)
            return result(task, "Support ticket prepared by the trusted backend.", data=data)
        handoff = await call_tool(self.tools[task.tool_name], data, principal)
        if not isinstance(handoff, dict) or not handoff.get("handoff_id"):
            return failure(task, "HANDOFF_FAILED", "Human handoff was not verified.")
        data.update(handoff)
        data.setdefault("handoff_status", "REQUESTED")
        return result(task, f"Human handoff status: {data['handoff_status']}.", data=data, handoff_id=handoff["handoff_id"])
