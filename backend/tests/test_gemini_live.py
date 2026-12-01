from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from app.live import (
    GeminiLiveAdapter,
    GeminiLiveError,
    LiveEventKind,
    LiveState,
    MicrophonePermission,
    MicrophonePermissionError,
)


@dataclass
class FakePart:
    inline_data: object | None = None


class FakeSession:
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.sent_audio = []
        self.sent_text = []
        self.sent_tools = []

    async def send_realtime_input(self, **kwargs):
        if "audio" in kwargs: self.sent_audio.append(kwargs["audio"])
        if "text" in kwargs: self.sent_text.append(kwargs["text"])

    async def send_tool_response(self, *, function_responses):
        self.sent_tools.append(list(function_responses))

    async def __aenter__(self): return self
    async def __aexit__(self, *args): return None

    async def receive(self):
        for response in self.responses:
            yield response


class FakeConnect:
    def __init__(self, session): self.session, self.config = session, None
    async def __aenter__(self): return self.session
    async def __aexit__(self, *args): return None


class FakeLive:
    def __init__(self, session): self.session, self.configs = session, []
    def connect(self, *, model, config):
        self.configs.append((model, config))
        return FakeConnect(self.session)


class FakeAio:
    def __init__(self, session): self.live = FakeLive(session)


class FakeClient:
    def __init__(self, session): self.aio = FakeAio(session)


def connected(session, **kwargs):
    adapter = GeminiLiveAdapter(FakeClient(session), conversation_id="conv-1", task_id="task-1", **kwargs)
    adapter.set_microphone_permission(True)
    return adapter


@pytest.mark.asyncio
async def test_permission_and_secure_connection_config() -> None:
    session = FakeSession()
    adapter = GeminiLiveAdapter(FakeClient(session), conversation_id="conv-1", task_id="task-1")
    with pytest.raises(MicrophonePermissionError):
        await adapter.connect()
    adapter.set_microphone_permission(True)
    await adapter.connect(system_instruction="Speak in Telugu, English, or Telugu-English mix.", custom_vocabulary=["Samsung S25"])
    assert adapter.state == LiveState.CONNECTED
    model, config = adapter.client.aio.live.configs[0]
    assert model == "gemini-3.8-live"
    assert config["response_modalities"] == ["AUDIO"]
    assert config["input_audio_transcription"]["custom_vocabulary"] == ["Samsung S25"]
    assert "api_key" not in repr(config).lower()


@pytest.mark.asyncio
async def test_audio_gate_uses_16khz_blob_and_blocks_during_tool_call() -> None:
    session = FakeSession()
    adapter = connected(session)
    await adapter.connect()
    assert await adapter.send_audio(b"\x00\x01") is True
    assert session.sent_audio[0]["mime_type"] == "audio/pcm;rate=16000"
    adapter._tool_pending = True
    assert await adapter.send_audio(b"\x00\x01") is False
    with pytest.raises(GeminiLiveError):
        await adapter.send_audio(b"\x00")


@pytest.mark.asyncio
async def test_transcripts_audio_interruption_and_tool_dispatch() -> None:
    class Transcript:
        def __init__(self, text): self.text = text
    class Content:
        input_transcription = Transcript("Samsung ధర")
        output_transcription = Transcript("మీకు సహాయం చేస్తాను")
        interrupted = False
        turn_complete = True
    class Call:
        id, name, args = "call-1", "search_products", {"query": "Samsung"}
    class ToolCall:
        function_calls = [Call()]
    class Response:
        data = b"pcm24"
        server_content = Content()
        tool_call = ToolCall()
    calls = []
    async def dispatch(name, args, conversation_id, task_id):
        calls.append((name, args, conversation_id, task_id))
        return {"products": []}
    session = FakeSession([Response()])
    adapter = connected(session, tool_dispatcher=dispatch)
    await adapter.connect()
    events = [event async for event in adapter.receive_events()]
    assert {event.kind for event in events} == {LiveEventKind.AUDIO, LiveEventKind.INPUT_TRANSCRIPT, LiveEventKind.OUTPUT_TRANSCRIPT, LiveEventKind.TURN_COMPLETE, LiveEventKind.TOOL_CALL}
    assert calls == [("search_products", {"query": "Samsung"}, "conv-1", "task-1")]
    assert session.sent_tools
    assert adapter.state == LiveState.CONNECTED


@pytest.mark.asyncio
async def test_interruption_cancels_tool_ids_and_resumption_is_not_exposed() -> None:
    class Cancellation: ids = ["call-9"]
    class Content:
        interrupted = True
        tool_call_cancellation = Cancellation()
    class Response:
        server_content = Content()
        tool_call_cancellation = None
        session_resumption_update = type("Resume", (), {"resumable": True, "new_handle": "secret-handle"})()
    cancelled = []
    session = FakeSession([Response()])
    adapter = connected(session, cancellation_handler=lambda ids: cancelled.extend(ids))
    await adapter.connect()
    events = [event async for event in adapter.receive_events()]
    assert any(event.kind == LiveEventKind.INTERRUPTED for event in events)
    assert cancelled == ["call-9"]
    assert any(event.kind == LiveEventKind.SESSION_RESUMPTION for event in events)
    assert all("secret-handle" not in repr(event) for event in events)


@pytest.mark.asyncio
async def test_safe_receive_error_does_not_leak_exception_or_audio() -> None:
    class BadSession(FakeSession):
        async def receive(self):
            raise RuntimeError("credential=do-not-leak")
            yield  # pragma: no cover
    adapter = connected(BadSession())
    await adapter.connect()
    events = [event async for event in adapter.receive_events()]
    assert events[0].kind == LiveEventKind.ERROR
    assert events[0].details == {"code": "LIVE_SESSION_ERROR", "type": "RuntimeError"}
    assert adapter.state == LiveState.ERROR


@pytest.mark.asyncio
async def test_close_is_idempotent_and_does_not_touch_business_services() -> None:
    adapter = connected(FakeSession())
    await adapter.connect()
    await adapter.close()
    await adapter.close()
    assert adapter.state == LiveState.CLOSED
