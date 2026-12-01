"""Framework-independent pure Python + asyncio SwarmCoordinator (Agent A)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from app.swarm.contracts import (
    ActionKind,
    AgentResult,
    AgentRole,
    AgentSpec,
    InputValidationStatus,
    LanguageCode,
    PreparedTransaction,
    PreparedTxStatus,
    Principal,
    SwarmError,
    SwarmMessage,
    SwarmTask,
    TaskStatus,
    TaskTrace,
    ToolStatus,
    TxVerificationResult,
)
from app.swarm.registry import RegistryError, SwarmRegistry

REDACTED_VALUE = "[REDACTED]"

_EXACT_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "gemini_api_key",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "session_token",
        "jwt",
        "password",
        "passwd",
        "secret",
        "client_secret",
        "authorization",
        "auth",
        "private_key",
        "credential",
        "credentials",
        "phone",
        "phone_number",
        "email",
        "address",
        "street_address",
        "pcm_audio",
        "raw_audio",
    }
)

_SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "token",
    "password",
    "passwd",
    "secret",
    "authorization",
    "private_key",
    "credential",
)

_SPOOFED_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "price",
        "unit_price",
        "line_total",
        "subtotal",
        "tax_amount",
        "discount_amount",
        "total",
        "override_price",
        "price_override",
        "unit_price_override",
        "total_override",
        "discount_override",
        "custom_price",
        "spoofed_price",
        "explicitly_confirmed",
        "auto_confirm",
        "skip_confirmation",
        "bypass_confirmation",
        "force_confirm",
        "force_commit",
        "is_confirmed",
        "confirmed",
        "role_override",
        "user_id_override",
        "principal_override",
        "is_admin",
        "trusted",
        "is_untrusted_data",
    }
)


class ReadTaskRequest(BaseModel):
    """Descriptor for an independent read task executed via dispatch_parallel_reads."""

    assigned_agent: AgentRole | str
    tool_name: str
    action_kind: ActionKind = ActionKind.READ
    payload: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None
    tool_call_id: str | None = None
    parent_task_id: str | None = None
    language: LanguageCode | None = None
    timeout_ms: int = 5000
    max_attempts: int = 2


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _is_sensitive_key(key: str) -> bool:
    normalized = key.strip().lower()
    if normalized in _EXACT_SENSITIVE_KEYS:
        return True
    return any(sub in normalized for sub in _SENSITIVE_KEY_SUBSTRINGS)


def redact_secrets(value: Any, *, _key: str | None = None) -> Any:
    """Recursively redact sensitive keys and bearer credentials for safe tracing."""
    if _key is not None and _is_sensitive_key(_key):
        return REDACTED_VALUE
    if isinstance(value, dict):
        return {str(k): redact_secrets(v, _key=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return [redact_secrets(item) for item in value]
    if isinstance(value, str) and value.strip().lower().startswith("bearer "):
        return REDACTED_VALUE
    return value


def sanitize_untrusted_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Strip spoofed price, confirmation, and auth override keys from untrusted input."""
    stripped: list[str] = []

    def _clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            cleaned: dict[str, Any] = {}
            for k, v in obj.items():
                key_str = str(k)
                if key_str.strip().lower() in _SPOOFED_OVERRIDE_KEYS:
                    stripped.append(key_str)
                    continue
                cleaned[key_str] = _clean(v)
            return cleaned
        if isinstance(obj, list):
            return [_clean(item) for item in obj]
        return obj

    result = _clean(payload)
    return result, stripped


def canonical_payload_hash(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hash of a normalized JSON payload."""
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class SwarmCoordinator:
    """Central deterministic orchestrator for the five-agent CHARAN AI Swarm."""

    MAX_HOPS_CEILING: int = 6

    def __init__(
        self,
        registry: SwarmRegistry | None = None,
        *,
        max_read_concurrency: int = 4,
        max_hops: int = 6,
        retry_backoff_seconds: float = 0.01,
    ) -> None:
        if max_read_concurrency < 1:
            raise ValueError("max_read_concurrency must be >= 1.")
        if not (1 <= max_hops <= self.MAX_HOPS_CEILING):
            raise ValueError(f"max_hops must be between 1 and {self.MAX_HOPS_CEILING}.")

        self.registry = registry or SwarmRegistry()
        self.max_read_concurrency = max_read_concurrency
        self.max_hops = max_hops
        self.retry_backoff_seconds = retry_backoff_seconds

        self._read_semaphore = asyncio.Semaphore(max_read_concurrency)
        self._conversation_locks: dict[str, asyncio.Lock] = {}
        self._tasks: dict[str, SwarmTask] = {}
        self._traces: list[TaskTrace] = []

        # Per-turn loop tracking keyed by (conversation_id, turn_id)
        self._turn_visited: dict[tuple[str, str], set[tuple[str, str, str]]] = {}
        self._turn_hops: dict[tuple[str, str], int] = {}

        # Active in-flight read tasks & committed write protection for barge-in
        self._inflight_read_tasks: dict[str, asyncio.Task[AgentResult]] = {}
        self._cancelled_tool_call_ids: set[str] = set()
        self._committed_tool_call_ids: set[str] = set()
        self._active_write_tool_call_ids: set[str] = set()

    def register(self, spec: AgentSpec) -> AgentSpec:
        """Register an AgentSpec through the underlying SwarmRegistry."""
        return self.registry.register(spec)

    def register_agent(
        self,
        role: AgentRole | str,
        handler: Any,
        allowed_actions: frozenset[ActionKind] | set[ActionKind] | None = None,
        allowed_tools: frozenset[str] | set[str] | None = None,
    ) -> AgentSpec:
        """Convenience wrapper delegating agent registration to SwarmRegistry."""
        return self.registry.register_agent(
            role=role,
            handler=handler,
            allowed_actions=allowed_actions,
            allowed_tools=allowed_tools,
        )

    def reset_turn(self, conversation_id: str, turn_id: str = "default") -> None:
        """Reset per-turn loop-detection state for a new user turn."""
        key = (conversation_id, turn_id)
        self._turn_visited.pop(key, None)
        self._turn_hops.pop(key, None)

    def get_task(self, task_id: str) -> SwarmTask | None:
        return self._tasks.get(task_id)

    @property
    def tasks(self) -> dict[str, SwarmTask]:
        return dict(self._tasks)

    @property
    def traces(self) -> list[TaskTrace]:
        return list(self._traces)

    def get_traces(self, conversation_id: str | None = None) -> list[TaskTrace]:
        if conversation_id is None:
            return list(self._traces)
        return [trace for trace in self._traces if trace.conversation_id == conversation_id]

    def _get_conversation_lock(self, conversation_id: str) -> asyncio.Lock:
        lock = self._conversation_locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._conversation_locks[conversation_id] = lock
        return lock

    def cancel_tool_calls(self, tool_call_ids: Sequence[str]) -> list[str]:
        """Cancel matching in-flight READ tasks on barge-in without disturbing writes."""
        cancelled: list[str] = []
        for tool_call_id in tool_call_ids:
            if tool_call_id in self._committed_tool_call_ids:
                continue
            if tool_call_id in self._active_write_tool_call_ids:
                continue
            self._cancelled_tool_call_ids.add(tool_call_id)
            async_task = self._inflight_read_tasks.get(tool_call_id)
            if async_task is not None and not async_task.done():
                async_task.cancel()
                cancelled.append(tool_call_id)
        return cancelled

    async def dispatch_task(
        self,
        conversation_id: str,
        assigned_agent: AgentRole | str,
        action_kind: ActionKind,
        tool_name: str,
        principal: Principal,
        payload: dict[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
        tool_call_id: str | None = None,
        parent_task_id: str | None = None,
        correlation_id: str | None = None,
        turn_id: str | None = None,
        hop_count: int = 0,
        language: LanguageCode | None = None,
        timeout_ms: int = 5000,
        max_attempts: int = 2,
        prepared_transaction: PreparedTransaction | None = None,
    ) -> AgentResult:
        """Validate, authorize, schedule, execute, and trace a single SwarmTask."""
        return await self._dispatch_single(
            conversation_id=conversation_id,
            assigned_agent=assigned_agent,
            action_kind=action_kind,
            tool_name=tool_name,
            principal=principal,
            payload=payload,
            idempotency_key=idempotency_key,
            tool_call_id=tool_call_id,
            parent_task_id=parent_task_id,
            correlation_id=correlation_id,
            turn_id=turn_id,
            hop_count=hop_count,
            language=language,
            timeout_ms=timeout_ms,
            max_attempts=max_attempts,
            prepared_transaction=prepared_transaction,
            count_turn_hop=True,
        )

    async def dispatch_parallel_reads(
        self,
        conversation_id: str,
        principal: Principal,
        requests: Sequence[ReadTaskRequest | dict[str, Any]],
        *,
        turn_id: str | None = None,
        correlation_id: str | None = None,
        hop_count: int = 0,
    ) -> list[AgentResult]:
        """Execute independent READ tasks in bounded parallel using Semaphore and gather."""
        if not requests:
            return []

        batch_turn_id = turn_id or "default"
        batch_correlation_id = correlation_id or str(uuid4())
        parsed_requests = [
            req if isinstance(req, ReadTaskRequest) else ReadTaskRequest(**req)
            for req in requests
        ]

        # Count the parallel fan-out as a single routing hop against the turn ceiling.
        turn_key = (conversation_id, batch_turn_id)
        current_hops = self._turn_hops.get(turn_key, 0)
        effective_hop = max(hop_count, current_hops)
        if effective_hop < self.max_hops:
            self._turn_hops[turn_key] = effective_hop + 1

        async def _run_one(req: ReadTaskRequest) -> AgentResult:
            if req.action_kind != ActionKind.READ:
                return await self._reject_non_read_in_parallel_batch(
                    conversation_id=conversation_id,
                    req=req,
                )
            return await self._dispatch_single(
                conversation_id=conversation_id,
                assigned_agent=req.assigned_agent,
                action_kind=ActionKind.READ,
                tool_name=req.tool_name,
                principal=principal,
                payload=req.payload,
                idempotency_key=req.idempotency_key,
                tool_call_id=req.tool_call_id,
                parent_task_id=req.parent_task_id,
                correlation_id=batch_correlation_id,
                turn_id=batch_turn_id,
                hop_count=effective_hop,
                language=req.language,
                timeout_ms=req.timeout_ms,
                max_attempts=req.max_attempts,
                prepared_transaction=None,
                count_turn_hop=False,
            )

        raw_results = await asyncio.gather(
            *(_run_one(req) for req in parsed_requests),
            return_exceptions=True,
        )

        results: list[AgentResult] = []
        for idx, item in enumerate(raw_results):
            if isinstance(item, AgentResult):
                results.append(item)
            elif isinstance(item, asyncio.CancelledError):
                req = parsed_requests[idx]
                agent = self._safe_role(req.assigned_agent)
                results.append(
                    AgentResult(
                        task_id=str(uuid4()),
                        agent=agent,
                        status=TaskStatus.CANCELLED,
                        summary="Parallel read task cancelled.",
                        duration_ms=0,
                    )
                )
            else:
                req = parsed_requests[idx]
                agent = self._safe_role(req.assigned_agent)
                results.append(
                    AgentResult(
                        task_id=str(uuid4()),
                        agent=agent,
                        status=TaskStatus.FAILED,
                        summary=f"Parallel read failed unexpectedly: {item}",
                        duration_ms=0,
                        error=SwarmError(
                            code="PARALLEL_READ_ERROR",
                            message=str(item),
                            retryable=False,
                        ),
                    )
                )
        return results

    @staticmethod
    def _safe_role(agent: AgentRole | str) -> AgentRole:
        try:
            return SwarmRegistry.coerce_role(agent)
        except RegistryError:
            return AgentRole.COORDINATOR

    async def _reject_non_read_in_parallel_batch(
        self,
        *,
        conversation_id: str,
        req: ReadTaskRequest,
    ) -> AgentResult:
        now = _utc_now()
        task_id = str(uuid4())
        role = self._safe_role(req.assigned_agent)
        error = SwarmError(
            code="PERMISSION_DENIED",
            message="dispatch_parallel_reads only accepts ActionKind.READ tasks.",
            retryable=False,
        )
        task = SwarmTask(
            conversation_id=conversation_id or "invalid",
            task_id=task_id,
            assigned_agent=role,
            action_kind=req.action_kind,
            tool_name=req.tool_name,
            tool_call_id=req.tool_call_id,
            status=TaskStatus.FAILED,
            input_validation_status=InputValidationStatus.REJECTED,
            idempotency_key=req.idempotency_key or str(uuid4()),
            attempt=1,
            max_attempts=1,
            timeout_ms=max(250, min(30000, req.timeout_ms)),
            created_at=now,
            started_at=now,
            completed_at=now,
            duration_ms=0,
            parent_task_id=req.parent_task_id,
            payload={},
            error=error,
        )
        self._tasks[task_id] = task
        result = AgentResult(
            task_id=task_id,
            agent=role,
            status=TaskStatus.FAILED,
            summary=error.message,
            duration_ms=0,
            error=error,
        )
        self._record_trace(task=task, result=result, tool_status=ToolStatus.ERROR, language=req.language)
        return result

    async def _dispatch_single(
        self,
        *,
        conversation_id: str,
        assigned_agent: AgentRole | str,
        action_kind: ActionKind,
        tool_name: str,
        principal: Principal,
        payload: dict[str, Any] | None,
        idempotency_key: str | None,
        tool_call_id: str | None,
        parent_task_id: str | None,
        correlation_id: str | None,
        turn_id: str | None,
        hop_count: int,
        language: LanguageCode | None,
        timeout_ms: int,
        max_attempts: int,
        prepared_transaction: PreparedTransaction | None,
        count_turn_hop: bool,
    ) -> AgentResult:
        created_at = _utc_now()
        task_id = str(uuid4())
        resolved_corr_id = correlation_id or str(uuid4())
        resolved_idempotency = idempotency_key or str(uuid4())
        resolved_turn_id = turn_id or "default"

        try:
            role = SwarmRegistry.coerce_role(assigned_agent)
        except RegistryError as exc:
            error = SwarmError(code="UNKNOWN_AGENT", message=str(exc), retryable=False)
            return AgentResult(
                task_id=task_id,
                agent=AgentRole.COORDINATOR,
                status=TaskStatus.FAILED,
                summary=error.message,
                duration_ms=0,
                error=error,
            )

        raw_payload = dict(payload) if isinstance(payload, dict) else None
        if raw_payload is None and payload is not None:
            error = SwarmError(
                code="INVALID_PAYLOAD",
                message="Task payload must be a JSON object dictionary.",
                retryable=False,
            )
            return self._finalize_rejected_task(
                task_id=task_id,
                conversation_id=conversation_id,
                role=role,
                action_kind=action_kind,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                parent_task_id=parent_task_id,
                idempotency_key=resolved_idempotency,
                created_at=created_at,
                timeout_ms=timeout_ms,
                max_attempts=max_attempts,
                sanitized_payload={},
                error=error,
                language=language,
            )

        sanitized_payload, stripped_keys = sanitize_untrusted_payload(raw_payload or {})

        if not conversation_id or not conversation_id.strip():
            error = SwarmError(
                code="INVALID_CONVERSATION_ID",
                message="conversation_id must be a non-empty string.",
                retryable=False,
            )
            return self._finalize_rejected_task(
                task_id=task_id,
                conversation_id="invalid",
                role=role,
                action_kind=action_kind,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                parent_task_id=parent_task_id,
                idempotency_key=resolved_idempotency,
                created_at=created_at,
                timeout_ms=timeout_ms,
                max_attempts=max_attempts,
                sanitized_payload=sanitized_payload,
                error=error,
                language=language,
            )

        if not (250 <= timeout_ms <= 30000):
            error = SwarmError(
                code="INVALID_TIMEOUT",
                message="timeout_ms must be between 250 and 30000.",
                retryable=False,
            )
            return self._finalize_rejected_task(
                task_id=task_id,
                conversation_id=conversation_id,
                role=role,
                action_kind=action_kind,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                parent_task_id=parent_task_id,
                idempotency_key=resolved_idempotency,
                created_at=created_at,
                timeout_ms=5000,
                max_attempts=max_attempts,
                sanitized_payload=sanitized_payload,
                error=error,
                language=language,
            )

        if not (1 <= max_attempts <= 5):
            error = SwarmError(
                code="INVALID_MAX_ATTEMPTS",
                message="max_attempts must be between 1 and 5.",
                retryable=False,
            )
            return self._finalize_rejected_task(
                task_id=task_id,
                conversation_id=conversation_id,
                role=role,
                action_kind=action_kind,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                parent_task_id=parent_task_id,
                idempotency_key=resolved_idempotency,
                created_at=created_at,
                timeout_ms=timeout_ms,
                max_attempts=2,
                sanitized_payload=sanitized_payload,
                error=error,
                language=language,
            )

        # 1. Least-privilege & RBAC authorization check
        auth = self.registry.authorize_dispatch(role, action_kind, tool_name, principal)
        if not auth.allowed:
            error = SwarmError(
                code=auth.error_code or "PERMISSION_DENIED",
                message=auth.reason or "Dispatch not authorized.",
                retryable=False,
            )
            return self._finalize_rejected_task(
                task_id=task_id,
                conversation_id=conversation_id,
                role=role,
                action_kind=action_kind,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                parent_task_id=parent_task_id,
                idempotency_key=resolved_idempotency,
                created_at=created_at,
                timeout_ms=timeout_ms,
                max_attempts=max_attempts,
                sanitized_payload=sanitized_payload,
                error=error,
                language=language,
            )

        # 2. Loop prevention: max_hops + per-turn deduplication key
        turn_key = (conversation_id, resolved_turn_id)
        current_turn_hops = self._turn_hops.get(turn_key, 0)
        effective_hop = max(hop_count, current_turn_hops) if count_turn_hop else hop_count
        if effective_hop >= self.max_hops or hop_count < 0:
            error = SwarmError(
                code="LOOP_DETECTED",
                message=f"Routing hop ceiling ({self.max_hops}) reached.",
                retryable=False,
                details={"hop_count": effective_hop, "max_hops": self.max_hops},
            )
            return self._finalize_rejected_task(
                task_id=task_id,
                conversation_id=conversation_id,
                role=role,
                action_kind=action_kind,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                parent_task_id=parent_task_id,
                idempotency_key=resolved_idempotency,
                created_at=created_at,
                timeout_ms=timeout_ms,
                max_attempts=max_attempts,
                sanitized_payload=sanitized_payload,
                error=error,
                language=language,
            )

        payload_hash = canonical_payload_hash(sanitized_payload)
        dedup_key = (role.value, tool_name, payload_hash)
        visited = self._turn_visited.setdefault(turn_key, set())
        if dedup_key in visited:
            error = SwarmError(
                code="LOOP_DETECTED",
                message=(
                    f"Duplicate dispatch rejected for ({role.value}, {tool_name}) "
                    "within the same turn."
                ),
                retryable=False,
                details={"dedup_hash": payload_hash},
            )
            return self._finalize_rejected_task(
                task_id=task_id,
                conversation_id=conversation_id,
                role=role,
                action_kind=action_kind,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                parent_task_id=parent_task_id,
                idempotency_key=resolved_idempotency,
                created_at=created_at,
                timeout_ms=timeout_ms,
                max_attempts=max_attempts,
                sanitized_payload=sanitized_payload,
                error=error,
                language=language,
            )

        # 3. Mandatory Confirmation Gate for InventoryOrderAgent COMMIT_WRITE
        if role == AgentRole.INVENTORY_ORDER and action_kind == ActionKind.COMMIT_WRITE:
            gate_error = self._validate_confirmation_gate(
                conversation_id=conversation_id,
                principal=principal,
                sanitized_payload=sanitized_payload,
                prepared_transaction=prepared_transaction,
                now=created_at,
            )
            if gate_error is not None:
                return self._finalize_rejected_task(
                    task_id=task_id,
                    conversation_id=conversation_id,
                    role=role,
                    action_kind=action_kind,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    parent_task_id=parent_task_id,
                    idempotency_key=resolved_idempotency,
                    created_at=created_at,
                    timeout_ms=timeout_ms,
                    max_attempts=max_attempts,
                    sanitized_payload=sanitized_payload,
                    error=gate_error,
                    language=language,
                    tx_verification_result=TxVerificationResult.REJECTED,
                )

        # Mark turn hop & dedup key once validated
        visited.add(dedup_key)
        if count_turn_hop:
            self._turn_hops[turn_key] = effective_hop + 1

        effective_max_attempts = max_attempts if action_kind == ActionKind.READ else 1
        task = SwarmTask(
            conversation_id=conversation_id,
            task_id=task_id,
            assigned_agent=role,
            action_kind=action_kind,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            status=TaskStatus.RUNNING,
            input_validation_status=InputValidationStatus.VALID,
            idempotency_key=resolved_idempotency,
            attempt=1,
            max_attempts=effective_max_attempts,
            timeout_ms=timeout_ms,
            created_at=created_at,
            started_at=_utc_now(),
            parent_task_id=parent_task_id,
            payload=sanitized_payload,
        )
        self._tasks[task_id] = task

        spec = self.registry.get(role)
        assert spec is not None  # Already verified by registry.authorize_dispatch

        message = SwarmMessage(
            message_id=str(uuid4()),
            conversation_id=conversation_id,
            task_id=task_id,
            correlation_id=resolved_corr_id,
            from_agent=AgentRole.COORDINATOR,
            to_agent=role,
            hop_count=effective_hop,
            language=language,
            is_untrusted_data=True,
            timestamp=_utc_now(),
            payload={
                **sanitized_payload,
                **(
                    {"_stripped_override_keys": stripped_keys}
                    if stripped_keys
                    else {}
                ),
            },
        )

        if action_kind == ActionKind.READ:
            return await self._execute_read_task(
                task=task,
                spec=spec,
                message=message,
                principal=principal,
                language=language,
            )

        return await self._execute_write_task(
            task=task,
            spec=spec,
            message=message,
            principal=principal,
            language=language,
        )

    def _finalize_rejected_task(
        self,
        *,
        task_id: str,
        conversation_id: str,
        role: AgentRole,
        action_kind: ActionKind,
        tool_name: str,
        tool_call_id: str | None,
        parent_task_id: str | None,
        idempotency_key: str,
        created_at: datetime,
        timeout_ms: int,
        max_attempts: int,
        sanitized_payload: dict[str, Any],
        error: SwarmError,
        language: LanguageCode | None,
        tx_verification_result: TxVerificationResult = TxVerificationResult.NOT_APPLICABLE,
    ) -> AgentResult:
        completed_at = _utc_now()
        task = SwarmTask(
            conversation_id=conversation_id,
            task_id=task_id,
            assigned_agent=role,
            action_kind=action_kind,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            status=TaskStatus.FAILED,
            input_validation_status=InputValidationStatus.REJECTED,
            idempotency_key=idempotency_key,
            attempt=1,
            max_attempts=max(1, min(5, max_attempts)),
            timeout_ms=max(250, min(30000, timeout_ms)),
            created_at=created_at,
            started_at=created_at,
            completed_at=completed_at,
            duration_ms=0,
            parent_task_id=parent_task_id,
            payload=sanitized_payload,
            error=error,
        )
        self._tasks[task_id] = task
        result = AgentResult(
            task_id=task_id,
            agent=role,
            status=TaskStatus.FAILED,
            summary=error.message,
            tx_verification_result=tx_verification_result,
            duration_ms=0,
            error=error,
        )
        self._record_trace(
            task=task,
            result=result,
            tool_status=ToolStatus.ERROR,
            language=language,
        )
        return result

    def _validate_confirmation_gate(
        self,
        *,
        conversation_id: str,
        principal: Principal,
        sanitized_payload: dict[str, Any],
        prepared_transaction: PreparedTransaction | None,
        now: datetime,
    ) -> SwarmError | None:
        if prepared_transaction is None:
            return SwarmError(
                code="CONFIRMATION_REQUIRED",
                message="COMMIT_WRITE requires an active PreparedTransaction.",
                retryable=False,
            )

        if prepared_transaction.status not in {
            PreparedTxStatus.PREPARED,
            PreparedTxStatus.CONFIRMED,
        }:
            return SwarmError(
                code="INVALID_TRANSACTION_STATUS",
                message=(
                    f"PreparedTransaction {prepared_transaction.confirmation_id!r} "
                    f"has non-committable status {prepared_transaction.status.value}."
                ),
                retryable=False,
            )

        if prepared_transaction.user_id != principal.user_id:
            return SwarmError(
                code="USER_MISMATCH",
                message="PreparedTransaction user_id does not match authenticated principal.",
                retryable=False,
            )

        if prepared_transaction.conversation_id != conversation_id:
            return SwarmError(
                code="CONVERSATION_MISMATCH",
                message="PreparedTransaction conversation_id does not match current conversation.",
                retryable=False,
            )

        if _as_utc(prepared_transaction.expires_at) <= _as_utc(now):
            return SwarmError(
                code="CONFIRMATION_EXPIRED",
                message="PreparedTransaction confirmation window has expired.",
                retryable=False,
            )

        expected_hash = PreparedTransaction.compute_line_items_hash(
            prepared_transaction.line_items
        )
        if prepared_transaction.line_items_hash != expected_hash:
            return SwarmError(
                code="LINE_ITEMS_HASH_MISMATCH",
                message="PreparedTransaction line_items_hash integrity check failed.",
                retryable=False,
            )

        payload_conf_id = sanitized_payload.get("confirmation_id")
        if payload_conf_id is not None and payload_conf_id != prepared_transaction.confirmation_id:
            return SwarmError(
                code="CONFIRMATION_ID_MISMATCH",
                message="Payload confirmation_id does not match PreparedTransaction.",
                retryable=False,
            )

        payload_hash = sanitized_payload.get("line_items_hash")
        if payload_hash is not None and payload_hash != prepared_transaction.line_items_hash:
            return SwarmError(
                code="LINE_ITEMS_HASH_MISMATCH",
                message="Payload line_items_hash does not match PreparedTransaction.",
                retryable=False,
            )

        if not prepared_transaction.explicitly_confirmed:
            return SwarmError(
                code="EXPLICIT_CONFIRMATION_REQUIRED",
                message="COMMIT_WRITE blocked: PreparedTransaction is not explicitly confirmed.",
                retryable=False,
            )

        return None

    async def _execute_read_task(
        self,
        *,
        task: SwarmTask,
        spec: AgentSpec,
        message: SwarmMessage,
        principal: Principal,
        language: LanguageCode | None,
    ) -> AgentResult:
        start_mono = time.monotonic()
        timeout_sec = task.timeout_ms / 1000.0
        tool_call_id = task.tool_call_id

        async def _run_attempt() -> AgentResult:
            async with self._read_semaphore:
                return await asyncio.wait_for(
                    spec.handler(task, message, principal),
                    timeout=timeout_sec,
                )

        while True:
            if tool_call_id and tool_call_id in self._cancelled_tool_call_ids:
                return self._complete_cancelled_task(
                    task=task,
                    start_mono=start_mono,
                    language=language,
                )

            exec_task = asyncio.create_task(_run_attempt())
            if tool_call_id:
                self._inflight_read_tasks[tool_call_id] = exec_task

            try:
                agent_result = await exec_task
            except asyncio.CancelledError:
                return self._complete_cancelled_task(
                    task=task,
                    start_mono=start_mono,
                    language=language,
                )
            except asyncio.TimeoutError:
                duration_ms = max(0, int((time.monotonic() - start_mono) * 1000))
                error = SwarmError(
                    code="TASK_TIMED_OUT",
                    message=f"Read task exceeded timeout of {task.timeout_ms} ms.",
                    retryable=False,
                )
                task.status = TaskStatus.TIMED_OUT
                task.completed_at = _utc_now()
                task.duration_ms = duration_ms
                task.error = error
                result = AgentResult(
                    task_id=task.task_id,
                    agent=task.assigned_agent,
                    status=TaskStatus.TIMED_OUT,
                    summary=error.message,
                    duration_ms=duration_ms,
                    error=error,
                )
                self._record_trace(
                    task=task,
                    result=result,
                    tool_status=ToolStatus.ERROR,
                    language=language,
                )
                return result
            except Exception as exc:
                duration_ms = max(0, int((time.monotonic() - start_mono) * 1000))
                error = SwarmError(
                    code="READ_EXECUTION_ERROR",
                    message=str(exc),
                    retryable=False,
                )
                task.status = TaskStatus.FAILED
                task.completed_at = _utc_now()
                task.duration_ms = duration_ms
                task.error = error
                result = AgentResult(
                    task_id=task.task_id,
                    agent=task.assigned_agent,
                    status=TaskStatus.FAILED,
                    summary=f"Read execution failed: {exc}",
                    duration_ms=duration_ms,
                    error=error,
                )
                self._record_trace(
                    task=task,
                    result=result,
                    tool_status=ToolStatus.ERROR,
                    language=language,
                )
                return result
            finally:
                if tool_call_id and self._inflight_read_tasks.get(tool_call_id) is exec_task:
                    self._inflight_read_tasks.pop(tool_call_id, None)

            # Check if barge-in arrived just before completion
            if tool_call_id and tool_call_id in self._cancelled_tool_call_ids:
                return self._complete_cancelled_task(
                    task=task,
                    start_mono=start_mono,
                    language=language,
                )

            if (
                agent_result.status == TaskStatus.FAILED
                and agent_result.error is not None
                and agent_result.error.retryable
                and task.attempt < task.max_attempts
            ):
                task.attempt += 1
                if self.retry_backoff_seconds > 0:
                    await asyncio.sleep(self.retry_backoff_seconds)
                continue

            duration_ms = max(0, int((time.monotonic() - start_mono) * 1000))
            final_result = agent_result.model_copy(update={"duration_ms": duration_ms})
            task.status = final_result.status
            task.completed_at = _utc_now()
            task.duration_ms = duration_ms
            task.result = final_result.data
            task.error = final_result.error
            tool_status = (
                ToolStatus.SUCCEEDED
                if final_result.status in {TaskStatus.COMPLETED, TaskStatus.AWAITING_CONFIRMATION}
                else ToolStatus.ERROR
            )
            self._record_trace(
                task=task,
                result=final_result,
                tool_status=tool_status,
                language=language,
            )
            return final_result

    def _complete_cancelled_task(
        self,
        *,
        task: SwarmTask,
        start_mono: float,
        language: LanguageCode | None,
    ) -> AgentResult:
        duration_ms = max(0, int((time.monotonic() - start_mono) * 1000))
        task.status = TaskStatus.CANCELLED
        task.completed_at = _utc_now()
        task.duration_ms = duration_ms
        task.result = None
        result = AgentResult(
            task_id=task.task_id,
            agent=task.assigned_agent,
            status=TaskStatus.CANCELLED,
            summary="Task cancelled due to user barge-in.",
            duration_ms=duration_ms,
        )
        self._record_trace(
            task=task,
            result=result,
            tool_status=ToolStatus.CANCELLED,
            language=language,
        )
        return result

    async def _execute_write_task(
        self,
        *,
        task: SwarmTask,
        spec: AgentSpec,
        message: SwarmMessage,
        principal: Principal,
        language: LanguageCode | None,
    ) -> AgentResult:
        start_mono = time.monotonic()
        timeout_sec = task.timeout_ms / 1000.0
        tool_call_id = task.tool_call_id
        lock = self._get_conversation_lock(task.conversation_id)

        if tool_call_id:
            self._active_write_tool_call_ids.add(tool_call_id)

        try:
            async with lock:
                try:
                    agent_result = await asyncio.wait_for(
                        spec.handler(task, message, principal),
                        timeout=timeout_sec,
                    )
                except asyncio.TimeoutError:
                    duration_ms = max(0, int((time.monotonic() - start_mono) * 1000))
                    is_commit = task.action_kind == ActionKind.COMMIT_WRITE
                    error = SwarmError(
                        code="UNCERTAIN_WRITE_STATE" if is_commit else "TASK_TIMED_OUT",
                        message=(
                            "Write timed out in uncertain state; status check by idempotency_key "
                            "required before any retry."
                            if is_commit
                            else f"Prepare write exceeded timeout of {task.timeout_ms} ms."
                        ),
                        retryable=False,
                        details={
                            "idempotency_key": task.idempotency_key,
                            "requires_status_check": is_commit,
                        },
                    )
                    task.status = TaskStatus.TIMED_OUT
                    task.completed_at = _utc_now()
                    task.duration_ms = duration_ms
                    task.error = error
                    result = AgentResult(
                        task_id=task.task_id,
                        agent=task.assigned_agent,
                        status=TaskStatus.TIMED_OUT,
                        summary=error.message,
                        tx_verification_result=TxVerificationResult.MISMATCH
                        if is_commit
                        else TxVerificationResult.NOT_APPLICABLE,
                        duration_ms=duration_ms,
                        error=error,
                    )
                    self._record_trace(
                        task=task,
                        result=result,
                        tool_status=ToolStatus.ERROR,
                        language=language,
                    )
                    return result
                except Exception as exc:
                    duration_ms = max(0, int((time.monotonic() - start_mono) * 1000))
                    is_commit = task.action_kind == ActionKind.COMMIT_WRITE
                    error = SwarmError(
                        code="UNCERTAIN_WRITE_STATE" if is_commit else "WRITE_EXECUTION_ERROR",
                        message=(
                            f"Commit write raised uncertain error ({exc}); "
                            "status check by idempotency_key required."
                            if is_commit
                            else f"Write execution failed: {exc}"
                        ),
                        retryable=False,
                        details={
                            "idempotency_key": task.idempotency_key,
                            "requires_status_check": is_commit,
                        },
                    )
                    task.status = TaskStatus.FAILED
                    task.completed_at = _utc_now()
                    task.duration_ms = duration_ms
                    task.error = error
                    result = AgentResult(
                        task_id=task.task_id,
                        agent=task.assigned_agent,
                        status=TaskStatus.FAILED,
                        summary=error.message,
                        tx_verification_result=TxVerificationResult.MISMATCH
                        if is_commit
                        else TxVerificationResult.NOT_APPLICABLE,
                        duration_ms=duration_ms,
                        error=error,
                    )
                    self._record_trace(
                        task=task,
                        result=result,
                        tool_status=ToolStatus.ERROR,
                        language=language,
                    )
                    return result

                duration_ms = max(0, int((time.monotonic() - start_mono) * 1000))
                # Never blindly retry COMMIT_WRITE even if handler returns retryable=True
                if (
                    task.action_kind == ActionKind.COMMIT_WRITE
                    and agent_result.status == TaskStatus.FAILED
                    and agent_result.error is not None
                    and agent_result.error.retryable
                ):
                    uncertain_error = SwarmError(
                        code="UNCERTAIN_WRITE_STATE",
                        message=(
                            "Commit write failed with uncertain outcome; status check by "
                            "idempotency_key required instead of blind retry."
                        ),
                        retryable=False,
                        details={
                            "idempotency_key": task.idempotency_key,
                            "requires_status_check": True,
                            "original_error_code": agent_result.error.code,
                        },
                    )
                    final_result = agent_result.model_copy(
                        update={
                            "duration_ms": duration_ms,
                            "error": uncertain_error,
                        }
                    )
                else:
                    final_result = agent_result.model_copy(update={"duration_ms": duration_ms})

                task.status = final_result.status
                task.completed_at = _utc_now()
                task.duration_ms = duration_ms
                task.result = final_result.data
                task.error = final_result.error

                if (
                    tool_call_id
                    and task.action_kind == ActionKind.COMMIT_WRITE
                    and final_result.status == TaskStatus.COMPLETED
                ):
                    self._committed_tool_call_ids.add(tool_call_id)

                tool_status = (
                    ToolStatus.SUCCEEDED
                    if final_result.status in {TaskStatus.COMPLETED, TaskStatus.AWAITING_CONFIRMATION}
                    else ToolStatus.ERROR
                )
                self._record_trace(
                    task=task,
                    result=final_result,
                    tool_status=tool_status,
                    language=language,
                )
                return final_result
        finally:
            if tool_call_id:
                self._active_write_tool_call_ids.discard(tool_call_id)

    def _record_trace(
        self,
        *,
        task: SwarmTask,
        result: AgentResult,
        tool_status: ToolStatus,
        language: LanguageCode | None,
    ) -> None:
        handoff_status = str(result.data.get("handoff_status", "NONE"))
        tx_result = (
            result.tx_verification_result
            if isinstance(result.tx_verification_result, TxVerificationResult)
            else TxVerificationResult.NOT_APPLICABLE
        )
        trace = TaskTrace(
            conversation_id=task.conversation_id,
            task_id=task.task_id,
            parent_task_id=task.parent_task_id,
            tool_call_id=task.tool_call_id,
            assigned_agent=task.assigned_agent,
            action_kind=task.action_kind,
            tool_name=task.tool_name,
            agent_status=task.status,
            tool_status=tool_status,
            input_validation_status=task.input_validation_status,
            created_at=task.created_at,
            started_at=task.started_at,
            completed_at=task.completed_at,
            task_duration_ms=result.duration_ms,
            language_detected=language,
            tx_verification_result=tx_result,
            retry_count=max(0, task.attempt - 1),
            handoff_status=handoff_status,
            error_code=result.error.code if result.error is not None else None,
            redacted_payload=redact_secrets(task.payload),
            redacted_result=redact_secrets(result.data),
        )
        self._traces.append(trace)
