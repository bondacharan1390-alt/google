"""Secure, testable adapter for the official Google GenAI Live API.

This module deliberately contains no business service implementation. Tool calls
are handed to an injected dispatcher so the existing SwarmCoordinator remains
the only orchestration boundary.
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from app.swarm.contracts import ActionKind, AgentRole, Principal
from app.swarm.coordinator import SwarmCoordinator
from app.swarm.agents.language_agent import detect_supported_language
from app.swarm.contracts import LanguageCode


class LiveState(StrEnum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    TOOL_PENDING = "TOOL_PENDING"
    INTERRUPTED = "INTERRUPTED"
    ERROR = "ERROR"
    CLOSED = "CLOSED"


class MicrophonePermission(StrEnum):
    UNKNOWN = "UNKNOWN"
    GRANTED = "GRANTED"
    DENIED = "DENIED"


class LiveEventKind(StrEnum):
    AUDIO = "AUDIO"
    INPUT_TRANSCRIPT = "INPUT_TRANSCRIPT"
    OUTPUT_TRANSCRIPT = "OUTPUT_TRANSCRIPT"
    TOOL_CALL = "TOOL_CALL"
    INTERRUPTED = "INTERRUPTED"
    SESSION_RESUMPTION = "SESSION_RESUMPTION"
    GO_AWAY = "GO_AWAY"
    TURN_COMPLETE = "TURN_COMPLETE"
    ERROR = "ERROR"


class GeminiLiveError(RuntimeError):
    """Safe public adapter error; never includes credentials or raw audio."""


class MicrophonePermissionError(GeminiLiveError):
    pass


class LiveSession(Protocol):
    async def send_realtime_input(self, **kwargs: Any) -> None: ...
    async def send_tool_response(self, *, function_responses: Sequence[Any]) -> None: ...
    def receive(self) -> AsyncIterator[Any]: ...


class LiveClient(Protocol):
    @property
    def aio(self) -> Any: ...


ToolDispatcher = Callable[[str, Mapping[str, Any], str, str], Awaitable[Mapping[str, Any]] | Mapping[str, Any]]
CancellationHandler = Callable[[Sequence[str]], Any]


class CoordinatorToolDispatcher:
    """Routes model tool calls through the existing SwarmCoordinator only."""

    def __init__(
        self,
        coordinator: SwarmCoordinator,
        principal: Principal,
        routes: Mapping[str, tuple[AgentRole, ActionKind, str]],
    ) -> None:
        self.coordinator = coordinator
        self.principal = principal
        self.routes = dict(routes)

    async def __call__(
        self, name: str, args: Mapping[str, Any], conversation_id: str, task_id: str
    ) -> Mapping[str, Any]:
        route = self.routes.get(name)
        if route is None:
            return {"error": "Tool is not available in this session."}
        role, action, backend_tool = route
        result = await self.coordinator.dispatch_task(
            conversation_id=conversation_id,
            assigned_agent=role,
            action_kind=action,
            tool_name=backend_tool,
            principal=self.principal,
            payload=dict(args),
            idempotency_key=f"{conversation_id}:{task_id}:{name}",
            parent_task_id=task_id,
            turn_id=task_id,
        )
        return {
            "status": result.status.value,
            "summary": result.summary,
            "data": result.data,
            **({"error": result.error.code} if result.error else {}),
        }


@dataclass(frozen=True, slots=True)
class LiveEvent:
    kind: LiveEventKind
    data: bytes | None = None
    text: str | None = None
    name: str | None = None
    call_id: str | None = None
    args: Mapping[str, Any] = field(default_factory=dict)
    ids: tuple[str, ...] = ()
    language: LanguageCode | None = None
    response_language: LanguageCode | None = None
    details: Mapping[str, Any] = field(default_factory=dict)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _blob(data: bytes) -> Any:
    """Use the official SDK Blob type when installed; retain mockability otherwise."""
    try:
        from google.genai import types  # type: ignore[import-not-found]

        return types.Blob(data=data, mime_type="audio/pcm;rate=16000")
    except ModuleNotFoundError:
        return {"data": data, "mime_type": "audio/pcm;rate=16000"}


def _function_response(*, name: str, call_id: str, response: Mapping[str, Any]) -> Any:
    try:
        from google.genai import types  # type: ignore[import-not-found]

        return types.FunctionResponse(id=call_id, name=name, response=dict(response))
    except ModuleNotFoundError:
        return {"id": call_id, "name": name, "response": dict(response)}


class GeminiLiveAdapter:
    """Async Gemini Live session adapter with permission and interruption gates."""

    def __init__(
        self,
        client: LiveClient,
        *,
        conversation_id: str,
        task_id: str,
        model: str = "gemini-3.8-live",
        tool_dispatcher: ToolDispatcher | None = None,
        cancellation_handler: CancellationHandler | None = None,
    ) -> None:
        if not conversation_id.strip() or not task_id.strip():
            raise ValueError("conversation_id and task_id are required")
        self.client = client
        self.conversation_id = conversation_id
        self.task_id = task_id
        self.model = model
        self.tool_dispatcher = tool_dispatcher
        self.cancellation_handler = cancellation_handler
        self.state = LiveState.DISCONNECTED
        self.microphone_permission = MicrophonePermission.UNKNOWN
        self._session: LiveSession | None = None
        self._context: Any = None
        self._tool_pending = False
        self._tool_names: dict[str, str] = {}
        self._resumption_handle: str | None = None
        self._conversation_language: LanguageCode | None = None
        self._preferred_response_language: LanguageCode | None = None

    @classmethod
    def from_environment(cls, **kwargs: Any) -> "GeminiLiveAdapter":
        """Create the official client using its environment-based credential lookup."""
        try:
            from google import genai  # type: ignore[import-not-found]
        except ModuleNotFoundError as exc:
            raise GeminiLiveError("The official google-genai package is required to connect.") from exc
        # No key is read, printed, or accepted from browser payloads.
        client = genai.Client(http_options={"api_version": "v1beta"})
        return cls(client, **kwargs)

    def set_microphone_permission(self, granted: bool) -> MicrophonePermission:
        self.microphone_permission = MicrophonePermission.GRANTED if granted else MicrophonePermission.DENIED
        return self.microphone_permission

    def set_language_preference(self, value: str | LanguageCode | None) -> bool:
        """Set a valid Phase 5 preference; invalid or unsupported values are ignored."""
        if value is None or value == "":
            self._preferred_response_language = None
            return True
        try:
            candidate = value if isinstance(value, LanguageCode) else LanguageCode(str(value).strip().lower())
        except ValueError:
            return False
        if candidate not in {LanguageCode.TE, LanguageCode.EN, LanguageCode.TE_EN}:
            return False
        self._preferred_response_language = candidate
        return True

    def _config(self, *, system_instruction: str | None, tool_declarations: Sequence[Mapping[str, Any]], custom_vocabulary: Sequence[str]) -> dict[str, Any]:
        system_instruction = system_instruction or (
            "Respond in Telugu, English, or Telugu-English mixed language as appropriate. "
            "Preserve product names, brands, prices, and quantities. "
            "Do not claim support for Hindi, Tamil, or Kannada in this phase."
        )
        config: dict[str, Any] = {
            "response_modalities": ["AUDIO"],
            "input_audio_transcription": {"custom_vocabulary": list(custom_vocabulary)} if custom_vocabulary else {},
            "output_audio_transcription": {},
            "context_window_compression": {"sliding_window": {}},
            "session_resumption": {"handle": self._resumption_handle},
        }
        if system_instruction:
            config["system_instruction"] = system_instruction
        if self._preferred_response_language:
            config["system_instruction"] += f" User-selected response language: {self._preferred_response_language.value}."
        if tool_declarations:
            config["tools"] = list(tool_declarations)
        return config

    async def connect(
        self,
        *,
        system_instruction: str | None = None,
        tool_declarations: Sequence[Mapping[str, Any]] = (),
        custom_vocabulary: Sequence[str] = (),
    ) -> None:
        if self.microphone_permission != MicrophonePermission.GRANTED:
            raise MicrophonePermissionError("Microphone permission is required before opening a voice session.")
        if self.state in {LiveState.CONNECTING, LiveState.CONNECTED, LiveState.TOOL_PENDING}:
            return
        self.state = LiveState.CONNECTING
        try:
            self._context = self.client.aio.live.connect(
                model=self.model,
                config=self._config(
                    system_instruction=system_instruction,
                    tool_declarations=tool_declarations,
                    custom_vocabulary=custom_vocabulary,
                ),
            )
            self._session = await self._context.__aenter__()
            self.state = LiveState.CONNECTED
        except Exception as exc:
            self._session = None
            self._context = None
            self.state = LiveState.ERROR
            raise GeminiLiveError("Gemini Live session could not be opened.") from exc

    def _require_session(self) -> LiveSession:
        if self._session is None or self.state in {LiveState.DISCONNECTED, LiveState.CLOSED, LiveState.ERROR}:
            raise GeminiLiveError("Gemini Live session is not connected.")
        return self._session

    async def send_audio(self, chunk: bytes) -> bool:
        if self.microphone_permission != MicrophonePermission.GRANTED:
            raise MicrophonePermissionError("Microphone permission is not granted.")
        if not chunk:
            return False
        if len(chunk) % 2:
            raise GeminiLiveError("Audio must be 16-bit PCM bytes.")
        if self._tool_pending:
            return False
        await self._require_session().send_realtime_input(audio=_blob(chunk))
        return True

    async def send_audio_stream_end(self) -> bool:
        if self._tool_pending:
            return False
        await self._require_session().send_realtime_input(audio_stream_end=True)
        return True

    async def send_text(self, text: str) -> bool:
        if not text.strip() or self._tool_pending:
            return False
        await self._require_session().send_realtime_input(text=text)
        return True

    async def send_tool_response(self, *, name: str, call_id: str, response: Mapping[str, Any]) -> None:
        await self._require_session().send_tool_response(
            function_responses=[_function_response(name=name, call_id=call_id, response=response)]
        )
        self._tool_pending = False
        self.state = LiveState.CONNECTED

    async def receive_events(self) -> AsyncIterator[LiveEvent]:
        session = self._require_session()
        try:
            async for response in session.receive():
                async for event in self._events_from_response(response):
                    yield event
        except Exception as exc:
            self.state = LiveState.ERROR
            yield LiveEvent(LiveEventKind.ERROR, details={"code": "LIVE_SESSION_ERROR", "type": type(exc).__name__})

    async def _events_from_response(self, response: Any) -> AsyncIterator[LiveEvent]:
        content = _get(response, "server_content")
        if _get(content, "interrupted", False):
            self.state = LiveState.INTERRUPTED
            cancellation = _get(response, "tool_call_cancellation") or _get(content, "tool_call_cancellation")
            ids = tuple(_get(cancellation, "ids", ()) or ())
            if ids and self.cancellation_handler:
                outcome = self.cancellation_handler(ids)
                if inspect.isawaitable(outcome):
                    await outcome
            self._tool_pending = False
            yield LiveEvent(LiveEventKind.INTERRUPTED, ids=ids)
            self.state = LiveState.CONNECTED
        if _get(response, "data") is not None:
            yield LiveEvent(LiveEventKind.AUDIO, data=_get(response, "data"))
        if content:
            for attr, kind in (("input_transcription", LiveEventKind.INPUT_TRANSCRIPT), ("output_transcription", LiveEventKind.OUTPUT_TRANSCRIPT)):
                transcript = _get(content, attr)
                if transcript and _get(transcript, "text"):
                    text = _get(transcript, "text")
                    detected = detect_supported_language(text)
                    switched = False
                    if kind == LiveEventKind.INPUT_TRANSCRIPT and detected != LanguageCode.UNSUPPORTED:
                        switched = self._conversation_language is not None and self._conversation_language != detected
                        self._conversation_language = detected
                    response_language = self._preferred_response_language or self._conversation_language or detected
                    yield LiveEvent(
                        kind,
                        text=text,
                        language=detected,
                        response_language=response_language,
                        details={
                            "language_switched": switched,
                            "context_preserved": self._conversation_language is not None,
                        },
                    )
            if _get(content, "turn_complete", False):
                yield LiveEvent(LiveEventKind.TURN_COMPLETE)
        tool_call = _get(response, "tool_call")
        if tool_call:
            self._tool_pending = True
            self.state = LiveState.TOOL_PENDING
            calls = _get(tool_call, "function_calls", ()) or ()
            for call in calls:
                name, call_id = _get(call, "name", ""), _get(call, "id", "")
                args = _get(call, "args", {}) or {}
                self._tool_names[call_id] = name
                yield LiveEvent(LiveEventKind.TOOL_CALL, name=name, call_id=call_id, args=args)
            if self.tool_dispatcher and calls:
                responses = []
                for call in calls:
                    name, call_id = _get(call, "name", ""), _get(call, "id", "")
                    args = _get(call, "args", {}) or {}
                    try:
                        value = self.tool_dispatcher(name, args, self.conversation_id, self.task_id)
                        value = await value if inspect.isawaitable(value) else value
                        responses.append(_function_response(name=name, call_id=call_id, response=dict(value)))
                    except Exception:
                        responses.append(_function_response(name=name, call_id=call_id, response={"error": "Tool execution failed safely."}))
                await self._require_session().send_tool_response(function_responses=responses)
                self._tool_pending = False
                self.state = LiveState.CONNECTED
        resumption = _get(response, "session_resumption_update")
        if resumption and _get(resumption, "resumable") and _get(resumption, "new_handle"):
            self._resumption_handle = _get(resumption, "new_handle")
            yield LiveEvent(LiveEventKind.SESSION_RESUMPTION, details={"resumable": True})
        go_away = _get(response, "go_away")
        if go_away:
            yield LiveEvent(LiveEventKind.GO_AWAY, details={"time_left": str(_get(go_away, "time_left", ""))})

    async def close(self) -> None:
        if self._context is not None:
            try:
                await self._context.__aexit__(None, None, None)
            except Exception:
                pass
        self._session = None
        self._context = None
        self._tool_pending = False
        self.state = LiveState.CLOSED
