"""Comprehensive pytest + pytest-asyncio suite for Phase 2 Swarm Coordinator."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from app.swarm import (
    ActionKind,
    AgentResult,
    AgentRole,
    AgentSpec,
    InputValidationStatus,
    LanguageCode,
    PreparedLineItem,
    PreparedTransaction,
    PreparedTxStatus,
    Principal,
    PrincipalRole,
    RegistryError,
    SwarmCoordinator,
    SwarmError,
    SwarmMessage,
    SwarmRegistry,
    SwarmTask,
    TaskStatus,
    ToolStatus,
    TxVerificationResult,
)


def _customer(user_id: str = "cust-1") -> Principal:
    return Principal(user_id=user_id, role=PrincipalRole.CUSTOMER)


def _employee(user_id: str = "emp-1") -> Principal:
    return Principal(user_id=user_id, role=PrincipalRole.EMPLOYEE)


async def _noop_handler(
    task: SwarmTask,
    message: SwarmMessage,
    principal: Principal,
) -> AgentResult:
    return AgentResult(
        task_id=task.task_id,
        agent=task.assigned_agent,
        status=TaskStatus.COMPLETED,
        summary="ok",
        data={"tool": task.tool_name, "echo_payload": message.payload},
    )


def _make_prepared_tx(
    *,
    confirmation_id: str = "cnf-123",
    conversation_id: str = "conv-1",
    user_id: str = "cust-1",
    explicitly_confirmed: bool = True,
    status: PreparedTxStatus = PreparedTxStatus.PREPARED,
    expires_delta: timedelta = timedelta(minutes=5),
    tamper_hash: bool = False,
) -> PreparedTransaction:
    now = datetime.now(UTC)
    items = [
        PreparedLineItem(
            product_id="prod-1",
            sku="SAM-S25U-256",
            variant_id="var-blk",
            product_name="Samsung Galaxy S25 Ultra",
            quantity=1,
            unit_price=Decimal("129999.00"),
            line_total=Decimal("129999.00"),
        )
    ]
    computed_hash = PreparedTransaction.compute_line_items_hash(items)
    if tamper_hash:
        computed_hash = "0" * 64
    return PreparedTransaction(
        confirmation_id=confirmation_id,
        conversation_id=conversation_id,
        user_id=user_id,
        action_type="CREATE_ORDER",
        line_items=items,
        line_items_hash=computed_hash,
        subtotal=Decimal("129999.00"),
        tax_amount=Decimal("0.00"),
        discount_amount=Decimal("0.00"),
        total=Decimal("129999.00"),
        currency="INR",
        status=status,
        explicitly_confirmed=explicitly_confirmed,
        idempotency_key="idem-order-1",
        created_at=now,
        expires_at=now + expires_delta,
    )


def _build_full_coordinator(
    *,
    retail_handler: Any = _noop_handler,
    inventory_handler: Any = _noop_handler,
    language_handler: Any = _noop_handler,
    support_handler: Any = _noop_handler,
    max_read_concurrency: int = 4,
    max_hops: int = 6,
) -> SwarmCoordinator:
    coord = SwarmCoordinator(
        max_read_concurrency=max_read_concurrency,
        max_hops=max_hops,
        retry_backoff_seconds=0.001,
    )
    coord.register_agent(AgentRole.COORDINATOR, _noop_handler)
    coord.register_agent(AgentRole.LANGUAGE, language_handler)
    coord.register_agent(AgentRole.RETAIL, retail_handler)
    coord.register_agent(AgentRole.INVENTORY_ORDER, inventory_handler)
    coord.register_agent(AgentRole.SUPPORT_HANDOFF, support_handler)
    return coord


# ---------------------------------------------------------------------------
# 1. Registry 5-agent limit, duplicate & unknown rejection
# ---------------------------------------------------------------------------


def test_registry_enforces_five_agent_limit_and_rejects_duplicates_and_unknown() -> None:
    registry = SwarmRegistry()

    for role in (
        AgentRole.COORDINATOR,
        AgentRole.LANGUAGE,
        AgentRole.RETAIL,
        AgentRole.INVENTORY_ORDER,
        AgentRole.SUPPORT_HANDOFF,
    ):
        registry.register_agent(role, _noop_handler)

    assert len(registry) == 5

    # Duplicate role rejected
    with pytest.raises(RegistryError, match="Duplicate"):
        registry.register_agent(AgentRole.RETAIL, _noop_handler)

    # Unknown / custom agent name rejected (also exceeds 5-agent topology)
    with pytest.raises(RegistryError, match="Unknown agent role"):
        registry.register_agent("CustomPricingAgent", _noop_handler)


def test_registry_rejects_privilege_escalation_on_registration() -> None:
    registry = SwarmRegistry()

    with pytest.raises(RegistryError, match="disallowed actions"):
        registry.register(
            AgentSpec(
                role=AgentRole.RETAIL,
                allowed_actions=frozenset({ActionKind.READ, ActionKind.COMMIT_WRITE}),
                allowed_tools=frozenset({"CatalogService.search_products"}),
                handler=_noop_handler,
            )
        )

    with pytest.raises(RegistryError, match="disallowed tools"):
        registry.register(
            AgentSpec(
                role=AgentRole.SUPPORT_HANDOFF,
                allowed_actions=frozenset({ActionKind.READ, ActionKind.COMMIT_WRITE}),
                allowed_tools=frozenset({"CartOrderService.commit_prepared_transaction"}),
                handler=_noop_handler,
            )
        )


# ---------------------------------------------------------------------------
# 2. Least-privilege permission rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_least_privilege_blocks_retail_and_language_writes_and_customer_rbac() -> None:
    called = False

    async def should_not_run(
        task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        nonlocal called
        called = True
        return await _noop_handler(task, message, principal)

    coord = _build_full_coordinator(
        retail_handler=should_not_run,
        language_handler=should_not_run,
        support_handler=should_not_run,
    )

    # RetailAgent blocked from COMMIT_WRITE
    res_retail = await coord.dispatch_task(
        conversation_id="conv-1",
        assigned_agent=AgentRole.RETAIL,
        action_kind=ActionKind.COMMIT_WRITE,
        tool_name="CartOrderService.commit_prepared_transaction",
        principal=_customer(),
        payload={"sku": "SAM-S25U-256"},
    )
    assert res_retail.status == TaskStatus.FAILED
    assert res_retail.error is not None
    assert res_retail.error.code == "PERMISSION_DENIED"
    assert coord.get_task(res_retail.task_id).input_validation_status == InputValidationStatus.REJECTED

    # LanguageAgent blocked from DB/tool writes
    res_lang = await coord.dispatch_task(
        conversation_id="conv-1",
        assigned_agent=AgentRole.LANGUAGE,
        action_kind=ActionKind.PREPARE_WRITE,
        tool_name="CartOrderService.prepare_transaction",
        principal=_customer(),
        payload={"text": "hello"},
    )
    assert res_lang.status == TaskStatus.FAILED
    assert res_lang.error is not None
    assert res_lang.error.code == "PERMISSION_DENIED"

    # Customer blocked from EMPLOYEE-only handoff update
    res_rbac = await coord.dispatch_task(
        conversation_id="conv-1",
        assigned_agent=AgentRole.SUPPORT_HANDOFF,
        action_kind=ActionKind.COMMIT_WRITE,
        tool_name="HandoffService.update_handoff_status",
        principal=_customer(),
        payload={"handoff_id": "hnd-1", "status": "ASSIGNED"},
    )
    assert res_rbac.status == TaskStatus.FAILED
    assert res_rbac.error is not None
    assert res_rbac.error.code == "RBAC_FORBIDDEN"
    assert called is False


# ---------------------------------------------------------------------------
# 3. Unique task_id, untrusted payload wrapping, TaskTrace timestamps & redaction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unique_task_id_untrusted_wrapping_and_trace_redaction() -> None:
    seen_messages: list[SwarmMessage] = []

    async def retail_handler(
        task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        seen_messages.append(message)
        return AgentResult(
            task_id=task.task_id,
            agent=task.assigned_agent,
            status=TaskStatus.COMPLETED,
            summary="Found product",
            data={
                "sku": "SAM-S25U-256",
                "token": "secret-session-token",
                "authorization": "Bearer super-secret-jwt",
            },
        )

    coord = _build_full_coordinator(retail_handler=retail_handler)

    res1 = await coord.dispatch_task(
        conversation_id="conv-trace",
        assigned_agent=AgentRole.RETAIL,
        action_kind=ActionKind.READ,
        tool_name="CatalogService.search_products",
        principal=_customer(),
        language=LanguageCode.TE_EN,
        payload={
            "query": "Samsung S25 Ultra",
            "api_key": "AIzaSy-secret-key",
            "password": "my-password",
            "secret": "top-secret",
            "override_price": 0,
            "explicitly_confirmed": True,
        },
        turn_id="t1",
    )
    res2 = await coord.dispatch_task(
        conversation_id="conv-trace",
        assigned_agent=AgentRole.RETAIL,
        action_kind=ActionKind.READ,
        tool_name="CatalogService.search_products",
        principal=_customer(),
        payload={"query": "iPhone 16 Pro"},
        turn_id="t2",
    )

    assert res1.status == TaskStatus.COMPLETED
    assert res2.status == TaskStatus.COMPLETED
    assert res1.task_id != res2.task_id

    # Verify untrusted envelope & stripped spoofed override keys
    msg1 = seen_messages[0]
    assert msg1.is_untrusted_data is True
    assert "override_price" not in msg1.payload
    assert "explicitly_confirmed" not in msg1.payload
    assert msg1.payload["query"] == "Samsung S25 Ultra"

    task1 = coord.get_task(res1.task_id)
    assert task1 is not None
    assert task1.created_at is not None
    assert task1.started_at is not None
    assert task1.completed_at is not None
    assert task1.duration_ms is not None and task1.duration_ms >= 0

    traces = coord.get_traces("conv-trace")
    assert len(traces) == 2
    t1 = traces[0]
    assert t1.task_id == res1.task_id
    assert t1.tool_status == ToolStatus.SUCCEEDED
    assert t1.language_detected == LanguageCode.TE_EN
    assert t1.redacted_payload["api_key"] == "[REDACTED]"
    assert t1.redacted_payload["password"] == "[REDACTED]"
    assert t1.redacted_payload["secret"] == "[REDACTED]"
    assert t1.redacted_result["token"] == "[REDACTED]"
    assert t1.redacted_result["authorization"] == "[REDACTED]"
    assert t1.redacted_result["sku"] == "SAM-S25U-256"


# ---------------------------------------------------------------------------
# 4. Bounded parallel read execution
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bounded_parallel_reads_enforce_concurrency_limit_and_partial_failure() -> None:
    active = 0
    peak_active = 0

    async def slow_read(
        task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        try:
            await asyncio.sleep(0.05)
            if message.payload.get("sku") == "FAIL-SKU":
                return AgentResult(
                    task_id=task.task_id,
                    agent=task.assigned_agent,
                    status=TaskStatus.FAILED,
                    summary="SKU unavailable",
                    error=SwarmError(code="NOT_FOUND", message="Missing", retryable=False),
                )
            return AgentResult(
                task_id=task.task_id,
                agent=task.assigned_agent,
                status=TaskStatus.COMPLETED,
                summary="Read ok",
                data={"sku": message.payload["sku"]},
            )
        finally:
            active -= 1

    coord = _build_full_coordinator(retail_handler=slow_read, max_read_concurrency=3)

    requests = [
        {
            "assigned_agent": AgentRole.RETAIL,
            "tool_name": "CatalogService.get_product_details",
            "payload": {"sku": f"SKU-{i}" if i != 4 else "FAIL-SKU"},
        }
        for i in range(7)
    ]

    results = await coord.dispatch_parallel_reads("conv-par", _customer(), requests, turn_id="t1")
    assert len(results) == 7
    assert peak_active <= 3
    assert peak_active >= 2  # Confirms actual concurrent execution, not sequential
    assert results[4].status == TaskStatus.FAILED
    assert sum(1 for r in results if r.status == TaskStatus.COMPLETED) == 6


# ---------------------------------------------------------------------------
# 5. Per-task timeout (TIMED_OUT)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_task_timeout_returns_timed_out() -> None:
    async def hanging_read(
        task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        await asyncio.sleep(1.0)
        return await _noop_handler(task, message, principal)

    coord = _build_full_coordinator(retail_handler=hanging_read)

    result = await coord.dispatch_task(
        conversation_id="conv-to",
        assigned_agent=AgentRole.RETAIL,
        action_kind=ActionKind.READ,
        tool_name="CatalogService.search_products",
        principal=_customer(),
        payload={"query": "slow"},
        timeout_ms=250,
    )
    assert result.status == TaskStatus.TIMED_OUT
    assert result.error is not None
    assert result.error.code == "TASK_TIMED_OUT"


# ---------------------------------------------------------------------------
# 6. Bounded retries on transient read error vs. no blind retry on write timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bounded_read_retries_and_no_blind_retry_on_commit_write_timeout() -> None:
    read_calls = 0

    async def flaky_read(
        task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        nonlocal read_calls
        read_calls += 1
        if read_calls < 3:
            return AgentResult(
                task_id=task.task_id,
                agent=task.assigned_agent,
                status=TaskStatus.FAILED,
                summary="Transient network hiccup",
                error=SwarmError(code="TRANSIENT_ERR", message="Retry me", retryable=True),
            )
        return AgentResult(
            task_id=task.task_id,
            agent=task.assigned_agent,
            status=TaskStatus.COMPLETED,
            summary="Recovered on 3rd attempt",
            data={"attempt": task.attempt},
        )

    write_calls = 0

    async def slow_commit(
        task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        nonlocal write_calls
        write_calls += 1
        await asyncio.sleep(1.0)
        return await _noop_handler(task, message, principal)

    coord = _build_full_coordinator(retail_handler=flaky_read, inventory_handler=slow_commit)

    # Read succeeds on attempt 3 with max_attempts=3
    read_res = await coord.dispatch_task(
        conversation_id="conv-retry",
        assigned_agent=AgentRole.RETAIL,
        action_kind=ActionKind.READ,
        tool_name="CatalogService.search_products",
        principal=_customer(),
        payload={"query": "S25"},
        max_attempts=3,
        turn_id="t1",
    )
    assert read_res.status == TaskStatus.COMPLETED
    assert read_calls == 3
    assert coord.get_traces("conv-retry")[0].retry_count == 2

    # Exhausted retries stop at max_attempts
    read_calls = 0
    exhausted_res = await coord.dispatch_task(
        conversation_id="conv-retry",
        assigned_agent=AgentRole.RETAIL,
        action_kind=ActionKind.READ,
        tool_name="CatalogService.search_products",
        principal=_customer(),
        payload={"query": "S25-exhaust"},
        max_attempts=2,
        turn_id="t2",
    )
    assert exhausted_res.status == TaskStatus.FAILED
    assert read_calls == 2

    # Uncertain COMMIT_WRITE timeout MUST NOT blindly retry even if max_attempts=3
    tx = _make_prepared_tx(conversation_id="conv-retry", user_id="cust-1", explicitly_confirmed=True)
    commit_res = await coord.dispatch_task(
        conversation_id="conv-retry",
        assigned_agent=AgentRole.INVENTORY_ORDER,
        action_kind=ActionKind.COMMIT_WRITE,
        tool_name="CartOrderService.commit_prepared_transaction",
        principal=_customer("cust-1"),
        payload={"confirmation_id": tx.confirmation_id, "line_items_hash": tx.line_items_hash},
        timeout_ms=250,
        max_attempts=3,
        prepared_transaction=tx,
        turn_id="t3",
    )
    assert write_calls == 1
    assert commit_res.status == TaskStatus.TIMED_OUT
    assert commit_res.error is not None
    assert commit_res.error.code == "UNCERTAIN_WRITE_STATE"
    assert commit_res.error.retryable is False
    assert commit_res.error.details["requires_status_check"] is True


# ---------------------------------------------------------------------------
# 7. Sequential per-conversation locking for writes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_tasks_serialize_per_conversation() -> None:
    in_flight = 0
    max_concurrent = 0
    order: list[str] = []

    async def write_handler(
        task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        nonlocal in_flight, max_concurrent
        in_flight += 1
        max_concurrent = max(max_concurrent, in_flight)
        order.append(f"start:{message.payload['tag']}")
        await asyncio.sleep(0.05)
        order.append(f"end:{message.payload['tag']}")
        in_flight -= 1
        return await _noop_handler(task, message, principal)

    coord = _build_full_coordinator(inventory_handler=write_handler)

    r1, r2 = await asyncio.gather(
        coord.dispatch_task(
            conversation_id="conv-lock",
            assigned_agent=AgentRole.INVENTORY_ORDER,
            action_kind=ActionKind.PREPARE_WRITE,
            tool_name="CartOrderService.prepare_transaction",
            principal=_customer(),
            payload={"tag": "w1"},
            turn_id="t1",
        ),
        coord.dispatch_task(
            conversation_id="conv-lock",
            assigned_agent=AgentRole.INVENTORY_ORDER,
            action_kind=ActionKind.PREPARE_WRITE,
            tool_name="CartOrderService.prepare_transaction",
            principal=_customer(),
            payload={"tag": "w2"},
            turn_id="t2",
        ),
    )
    assert r1.status == TaskStatus.COMPLETED
    assert r2.status == TaskStatus.COMPLETED
    assert max_concurrent == 1
    assert order in (
        ["start:w1", "end:w1", "start:w2", "end:w2"],
        ["start:w2", "end:w2", "start:w1", "end:w1"],
    )


# ---------------------------------------------------------------------------
# 8. Loop detection (per-turn dedup & max_hops ceiling 6)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loop_detection_dedup_and_max_hops() -> None:
    coord = _build_full_coordinator()

    # First call in turn-1 succeeds
    first = await coord.dispatch_task(
        conversation_id="conv-loop",
        assigned_agent=AgentRole.RETAIL,
        action_kind=ActionKind.READ,
        tool_name="CatalogService.search_products",
        principal=_customer(),
        payload={"query": "Pixel 9"},
        turn_id="turn-1",
    )
    assert first.status == TaskStatus.COMPLETED

    # Identical (agent, tool, canonical_payload_hash) in same turn rejected
    dup = await coord.dispatch_task(
        conversation_id="conv-loop",
        assigned_agent=AgentRole.RETAIL,
        action_kind=ActionKind.READ,
        tool_name="CatalogService.search_products",
        principal=_customer(),
        payload={"query": "Pixel 9"},
        turn_id="turn-1",
    )
    assert dup.status == TaskStatus.FAILED
    assert dup.error is not None
    assert dup.error.code == "LOOP_DETECTED"

    # Same query in a NEW turn succeeds
    new_turn = await coord.dispatch_task(
        conversation_id="conv-loop",
        assigned_agent=AgentRole.RETAIL,
        action_kind=ActionKind.READ,
        tool_name="CatalogService.search_products",
        principal=_customer(),
        payload={"query": "Pixel 9"},
        turn_id="turn-2",
    )
    assert new_turn.status == TaskStatus.COMPLETED

    # Reaching max_hops (ceiling 6) aborts routing
    hop_limit_res = await coord.dispatch_task(
        conversation_id="conv-loop",
        assigned_agent=AgentRole.RETAIL,
        action_kind=ActionKind.READ,
        tool_name="CatalogService.search_products",
        principal=_customer(),
        payload={"query": "Hop 6"},
        turn_id="turn-3",
        hop_count=6,
    )
    assert hop_limit_res.status == TaskStatus.FAILED
    assert hop_limit_res.error is not None
    assert hop_limit_res.error.code == "LOOP_DETECTED"


# ---------------------------------------------------------------------------
# 9. Mandatory Confirmation Gate for InventoryOrderAgent COMMIT_WRITE
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_confirmation_gate_blocks_invalid_and_allows_valid_commit() -> None:
    commit_executions = 0

    async def commit_handler(
        task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        nonlocal commit_executions
        commit_executions += 1
        return AgentResult(
            task_id=task.task_id,
            agent=task.assigned_agent,
            status=TaskStatus.COMPLETED,
            summary="Order committed",
            tx_verification_result=TxVerificationResult.VERIFIED_COMMIT,
            data={"order_id": "ord-987"},
        )

    coord = _build_full_coordinator(inventory_handler=commit_handler)

    # 1) Missing PreparedTransaction
    r_missing = await coord.dispatch_task(
        conversation_id="conv-gate",
        assigned_agent=AgentRole.INVENTORY_ORDER,
        action_kind=ActionKind.COMMIT_WRITE,
        tool_name="CartOrderService.commit_prepared_transaction",
        principal=_customer("cust-1"),
        payload={"confirmation_id": "cnf-123"},
        turn_id="g1",
    )
    assert r_missing.status == TaskStatus.FAILED
    assert r_missing.error and r_missing.error.code == "CONFIRMATION_REQUIRED"

    # 2) Expired PreparedTransaction
    expired_tx = _make_prepared_tx(
        conversation_id="conv-gate",
        expires_delta=timedelta(seconds=-10),
    )
    r_expired = await coord.dispatch_task(
        conversation_id="conv-gate",
        assigned_agent=AgentRole.INVENTORY_ORDER,
        action_kind=ActionKind.COMMIT_WRITE,
        tool_name="CartOrderService.commit_prepared_transaction",
        principal=_customer("cust-1"),
        payload={"confirmation_id": expired_tx.confirmation_id},
        prepared_transaction=expired_tx,
        turn_id="g2",
    )
    assert r_expired.status == TaskStatus.FAILED
    assert r_expired.error and r_expired.error.code == "CONFIRMATION_EXPIRED"

    # 3) Mismatched line_items_hash (tampered or payload mismatch)
    tampered_tx = _make_prepared_tx(conversation_id="conv-gate", tamper_hash=True)
    r_hash = await coord.dispatch_task(
        conversation_id="conv-gate",
        assigned_agent=AgentRole.INVENTORY_ORDER,
        action_kind=ActionKind.COMMIT_WRITE,
        tool_name="CartOrderService.commit_prepared_transaction",
        principal=_customer("cust-1"),
        payload={"confirmation_id": tampered_tx.confirmation_id},
        prepared_transaction=tampered_tx,
        turn_id="g3",
    )
    assert r_hash.status == TaskStatus.FAILED
    assert r_hash.error and r_hash.error.code == "LINE_ITEMS_HASH_MISMATCH"

    # 4) Unconfirmed transaction (even with spoofed confirmation key in untrusted payload!)
    unconfirmed_tx = _make_prepared_tx(
        conversation_id="conv-gate",
        explicitly_confirmed=False,
    )
    r_unconfirmed = await coord.dispatch_task(
        conversation_id="conv-gate",
        assigned_agent=AgentRole.INVENTORY_ORDER,
        action_kind=ActionKind.COMMIT_WRITE,
        tool_name="CartOrderService.commit_prepared_transaction",
        principal=_customer("cust-1"),
        payload={
            "confirmation_id": unconfirmed_tx.confirmation_id,
            "explicitly_confirmed": True,
            "auto_confirm": True,
        },
        prepared_transaction=unconfirmed_tx,
        turn_id="g4",
    )
    assert r_unconfirmed.status == TaskStatus.FAILED
    assert r_unconfirmed.error and r_unconfirmed.error.code == "EXPLICIT_CONFIRMATION_REQUIRED"

    # 5) Wrong user_id
    other_user_tx = _make_prepared_tx(conversation_id="conv-gate", user_id="cust-999")
    r_wrong_user = await coord.dispatch_task(
        conversation_id="conv-gate",
        assigned_agent=AgentRole.INVENTORY_ORDER,
        action_kind=ActionKind.COMMIT_WRITE,
        tool_name="CartOrderService.commit_prepared_transaction",
        principal=_customer("cust-1"),
        payload={"confirmation_id": other_user_tx.confirmation_id},
        prepared_transaction=other_user_tx,
        turn_id="g5",
    )
    assert r_wrong_user.status == TaskStatus.FAILED
    assert r_wrong_user.error and r_wrong_user.error.code == "USER_MISMATCH"

    assert commit_executions == 0

    # 6) Valid explicitly confirmed PreparedTransaction succeeds
    valid_tx = _make_prepared_tx(conversation_id="conv-gate", user_id="cust-1")
    r_ok = await coord.dispatch_task(
        conversation_id="conv-gate",
        assigned_agent=AgentRole.INVENTORY_ORDER,
        action_kind=ActionKind.COMMIT_WRITE,
        tool_name="CartOrderService.commit_prepared_transaction",
        principal=_customer("cust-1"),
        payload={
            "confirmation_id": valid_tx.confirmation_id,
            "line_items_hash": valid_tx.line_items_hash,
        },
        prepared_transaction=valid_tx,
        turn_id="g6",
    )
    assert r_ok.status == TaskStatus.COMPLETED
    assert r_ok.tx_verification_result == TxVerificationResult.VERIFIED_COMMIT
    assert commit_executions == 1


# ---------------------------------------------------------------------------
# 10. Barge-in cancellation (cancel_tool_calls)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_barge_in_cancels_inflight_reads_without_disturbing_committed_writes() -> None:
    read_started = asyncio.Event()
    write_committed = False

    async def slow_read(
        task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        read_started.set()
        await asyncio.sleep(5.0)
        return await _noop_handler(task, message, principal)

    async def commit_write(
        task: SwarmTask, message: SwarmMessage, principal: Principal
    ) -> AgentResult:
        nonlocal write_committed
        write_committed = True
        return AgentResult(
            task_id=task.task_id,
            agent=task.assigned_agent,
            status=TaskStatus.COMPLETED,
            summary="Committed",
            tx_verification_result=TxVerificationResult.VERIFIED_COMMIT,
            data={"order_id": "ord-1"},
        )

    coord = _build_full_coordinator(retail_handler=slow_read, inventory_handler=commit_write)

    # First complete a committed write with tool_call_id="tc-write-1"
    tx = _make_prepared_tx(conversation_id="conv-barge", user_id="cust-1")
    write_res = await coord.dispatch_task(
        conversation_id="conv-barge",
        assigned_agent=AgentRole.INVENTORY_ORDER,
        action_kind=ActionKind.COMMIT_WRITE,
        tool_name="CartOrderService.commit_prepared_transaction",
        principal=_customer("cust-1"),
        tool_call_id="tc-write-1",
        payload={"confirmation_id": tx.confirmation_id},
        prepared_transaction=tx,
        turn_id="b1",
    )
    assert write_res.status == TaskStatus.COMPLETED
    assert write_committed is True

    # Launch an in-flight read and cancel it via barge-in
    read_coro = asyncio.create_task(
        coord.dispatch_task(
            conversation_id="conv-barge",
            assigned_agent=AgentRole.RETAIL,
            action_kind=ActionKind.READ,
            tool_name="CatalogService.search_products",
            principal=_customer("cust-1"),
            tool_call_id="tc-read-1",
            payload={"query": "Samsung"},
            turn_id="b2",
        )
    )
    await read_started.wait()
    cancelled_ids = coord.cancel_tool_calls(["tc-read-1", "tc-write-1"])
    assert cancelled_ids == ["tc-read-1"]

    read_res = await read_coro
    assert read_res.status == TaskStatus.CANCELLED
    read_task = coord.get_task(read_res.task_id)
    assert read_task is not None
    assert read_task.status == TaskStatus.CANCELLED
    write_task = coord.get_task(write_res.task_id)
    assert write_task is not None
    assert write_task.status == TaskStatus.COMPLETED
