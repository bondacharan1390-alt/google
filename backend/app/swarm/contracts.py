"""Canonical Pydantic v2 contracts and enumerations for the CHARAN AI Swarm."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AgentRole(StrEnum):
    """Fixed five-agent topology roles."""

    COORDINATOR = "SwarmCoordinator"
    LANGUAGE = "LanguageAgent"
    RETAIL = "RetailAgent"
    INVENTORY_ORDER = "InventoryOrderAgent"
    SUPPORT_HANDOFF = "SupportHandoffAgent"


class TaskStatus(StrEnum):
    """Lifecycle states of a SwarmTask."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


class InputValidationStatus(StrEnum):
    """Validation outcome for untrusted task payloads."""

    UNVALIDATED = "UNVALIDATED"
    VALID = "VALID"
    REJECTED = "REJECTED"


class LanguageCode(StrEnum):
    """Supported MVP languages and explicit unsupported marker."""

    TE = "te"
    EN = "en"
    TE_EN = "te-en"
    UNSUPPORTED = "unsupported"


class PreparedTxStatus(StrEnum):
    """State machine for two-phase PreparedTransaction records."""

    PREPARED = "PREPARED"
    CONFIRMED = "CONFIRMED"
    COMMITTED = "COMMITTED"
    EXPIRED = "EXPIRED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


class HandoffStatus(StrEnum):
    """Authoritative persisted states for human escalation."""

    REQUESTED = "REQUESTED"
    ACCEPTED = "ACCEPTED"
    ASSIGNED = "ASSIGNED"
    RESPONDED = "RESPONDED"
    FAILED = "FAILED"


class ActionKind(StrEnum):
    """Least-privilege action classifications enforced by SwarmRegistry."""

    READ = "READ"
    PREPARE_WRITE = "PREPARE_WRITE"
    COMMIT_WRITE = "COMMIT_WRITE"


class PrincipalRole(StrEnum):
    """Authenticated caller roles."""

    CUSTOMER = "CUSTOMER"
    EMPLOYEE = "EMPLOYEE"


class ToolStatus(StrEnum):
    """Tool execution status for structured telemetry."""

    CALLED = "CALLED"
    SUCCEEDED = "SUCCEEDED"
    CANCELLED = "CANCELLED"
    ERROR = "ERROR"


class TxVerificationResult(StrEnum):
    """Post-write verification / gate outcome."""

    NOT_APPLICABLE = "NOT_APPLICABLE"
    PREPARED = "PREPARED"
    VERIFIED_COMMIT = "VERIFIED_COMMIT"
    MISMATCH = "MISMATCH"
    REJECTED = "REJECTED"


class Principal(BaseModel):
    """Authenticated principal bound to the session (never from model output)."""

    user_id: str = Field(min_length=1)
    role: PrincipalRole


class SwarmError(BaseModel):
    """Structured typed error returned by agents or the coordinator."""

    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class SwarmTask(BaseModel):
    """Tracked unit of work dispatched by SwarmCoordinator."""

    conversation_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    assigned_agent: AgentRole
    action_kind: ActionKind = ActionKind.READ
    tool_name: str = ""
    tool_call_id: str | None = None
    status: TaskStatus = TaskStatus.PENDING
    input_validation_status: InputValidationStatus = InputValidationStatus.UNVALIDATED
    idempotency_key: str = Field(min_length=1)
    attempt: int = Field(default=1, ge=1)
    max_attempts: int = Field(default=2, ge=1, le=5)
    timeout_ms: int = Field(default=5000, ge=250, le=30000)
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_ms: int | None = Field(default=None, ge=0)
    parent_task_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: SwarmError | None = None


class SwarmMessage(BaseModel):
    """Internal typed envelope between SwarmCoordinator and specialist agents."""

    message_id: str
    conversation_id: str
    task_id: str
    correlation_id: str
    from_agent: AgentRole
    to_agent: AgentRole
    hop_count: int = Field(ge=0, le=6)
    language: LanguageCode | None = None
    is_untrusted_data: bool = True
    timestamp: datetime
    payload: dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    """Standardized result returned by every specialist agent."""

    task_id: str
    agent: AgentRole
    status: TaskStatus
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)
    tx_verification_result: TxVerificationResult | None = TxVerificationResult.NOT_APPLICABLE
    requires_confirmation: bool = False
    prepared_transaction_id: str | None = None
    handoff_id: str | None = None
    duration_ms: int = Field(default=0, ge=0)
    error: SwarmError | None = None


class PreparedLineItem(BaseModel):
    """Single server-priced line item inside a PreparedTransaction."""

    product_id: str
    sku: str
    variant_id: str | None = None
    product_name: str
    quantity: int = Field(gt=0)
    unit_price: Decimal = Field(ge=0)
    line_total: Decimal = Field(ge=0)


class PreparedTransaction(BaseModel):
    """Immutable server-calculated snapshot bridging Prepare and Confirmed Commit."""

    confirmation_id: str
    conversation_id: str
    user_id: str
    action_type: str
    line_items: list[PreparedLineItem] = Field(min_length=1)
    line_items_hash: str
    subtotal: Decimal = Field(ge=0)
    tax_amount: Decimal = Field(ge=0)
    discount_amount: Decimal = Field(ge=0)
    total: Decimal = Field(ge=0)
    currency: str = "INR"
    status: PreparedTxStatus = PreparedTxStatus.PREPARED
    explicitly_confirmed: bool = False
    idempotency_key: str
    created_at: datetime
    expires_at: datetime
    committed_order_id: str | None = None

    @staticmethod
    def compute_line_items_hash(line_items: Sequence[PreparedLineItem]) -> str:
        """Compute canonical SHA-256 hash over sorted (sku, variant_id, quantity, unit_price)."""
        canonical = sorted(
            (
                {
                    "sku": item.sku,
                    "variant_id": item.variant_id or "",
                    "quantity": item.quantity,
                    "unit_price": str(item.unit_price),
                }
                for item in line_items
            ),
            key=lambda row: (row["sku"], row["variant_id"], row["quantity"], row["unit_price"]),
        )
        encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class HandoffRecord(BaseModel):
    """Authoritative state record for human support escalation."""

    handoff_id: str
    conversation_id: str
    user_id: str
    ticket_id: str
    status: HandoffStatus = HandoffStatus.REQUESTED
    reason: str
    language_detected: LanguageCode
    conversation_summary: str
    assigned_employee_id: str | None = None
    requested_at: datetime
    updated_at: datetime
    failure_reason: str | None = None


class TaskTrace(BaseModel):
    """Structured redacted observability trace for each dispatched SwarmTask."""

    conversation_id: str
    task_id: str
    parent_task_id: str | None = None
    tool_call_id: str | None = None
    assigned_agent: AgentRole
    action_kind: ActionKind
    tool_name: str
    agent_status: TaskStatus
    tool_status: ToolStatus
    input_validation_status: InputValidationStatus
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    task_duration_ms: int = Field(default=0, ge=0)
    language_detected: LanguageCode | None = None
    tx_verification_result: TxVerificationResult = TxVerificationResult.NOT_APPLICABLE
    retry_count: int = Field(default=0, ge=0)
    handoff_status: str = "NONE"
    error_code: str | None = None
    redacted_payload: dict[str, Any] = Field(default_factory=dict)
    redacted_result: dict[str, Any] = Field(default_factory=dict)


AgentHandler = Callable[[SwarmTask, SwarmMessage, Principal], Awaitable[AgentResult]]


class AgentSpec(BaseModel):
    """Registration specification for a specialist or coordinator agent."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    role: AgentRole
    allowed_actions: frozenset[ActionKind]
    allowed_tools: frozenset[str]
    handler: AgentHandler

    @field_validator("handler")
    @classmethod
    def _validate_callable_handler(cls, value: AgentHandler) -> AgentHandler:
        if not callable(value):
            raise ValueError("AgentSpec.handler must be callable.")
        return value
