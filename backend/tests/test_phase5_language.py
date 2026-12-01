from __future__ import annotations

from pathlib import Path

import pytest

from app.live import GeminiLiveAdapter, LiveEventKind
from app.swarm import ActionKind, AgentRole, LanguageCode, Principal, PrincipalRole, SwarmCoordinator, TaskStatus, register_specialist_agents


TELUGU = "\u0c27\u0c30 \u0c0e\u0c02\u0c24"
HINDI = "\u092f\u0939 \u0939\u093f\u0902\u0926\u0940 \u0939\u0948"


def customer() -> Principal:
    return Principal(user_id="language-test-user", role=PrincipalRole.CUSTOMER)


async def detect(coord: SwarmCoordinator, text: str, *, conversation_id: str = "language-conv", **payload):
    return await coord.dispatch_task(
        conversation_id=conversation_id,
        assigned_agent=AgentRole.LANGUAGE,
        action_kind=ActionKind.READ,
        tool_name="LanguageService.detect_language",
        principal=customer(),
        payload={"text": text, **payload},
        turn_id=f"turn-{abs(hash(text))}-{len(payload)}",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected"),
    [(TELUGU, LanguageCode.TE), ("What is the price?", LanguageCode.EN), (f"Samsung {TELUGU}", LanguageCode.TE_EN)],
)
async def test_phase5_detects_telugu_english_and_code_switching(text, expected):
    coord = SwarmCoordinator()
    register_specialist_agents(coord)
    response = await detect(coord, text)
    assert response.status == TaskStatus.COMPLETED
    assert response.data["detected_language"] == expected
    assert response.data["language"] == expected


@pytest.mark.asyncio
async def test_response_language_preference_telugu_and_english_overrides_detection():
    coord = SwarmCoordinator()
    register_specialist_agents(coord)
    te = await detect(coord, "What is the price?", preferred_language="te", conversation_id="pref-te")
    en = await detect(coord, TELUGU, preferred_language="en", conversation_id="pref-en")
    assert te.data["preferred_response_language"] == LanguageCode.TE
    assert en.data["preferred_response_language"] == LanguageCode.EN
    assert te.data["language_preference_valid"] is True
    assert en.data["language_preference_valid"] is True


@pytest.mark.asyncio
async def test_switching_preserves_context_and_language_history():
    coord = SwarmCoordinator()
    register_specialist_agents(coord)
    first = await detect(coord, "Samsung Galaxy S25", conversation_id="switch")
    second = await detect(coord, TELUGU, conversation_id="switch")
    assert first.data["detected_language"] == LanguageCode.EN
    assert second.data["detected_language"] == LanguageCode.TE
    assert second.data["language_switched"] is True
    assert second.data["previous_language"] == LanguageCode.EN
    assert second.data["context_preserved"] is True
    assert second.data["conversation_language_history"] == ["en", "te"]
    assert "Samsung Galaxy S25" in second.data["product_names"]


@pytest.mark.asyncio
async def test_mixed_input_preserves_product_brand_price_numbers_and_quantity():
    coord = SwarmCoordinator()
    register_specialist_agents(coord)
    response = await detect(coord, f"Samsung Galaxy S25 Ultra {TELUGU} ₹1,299 2 units")
    assert response.data["detected_language"] == LanguageCode.TE_EN
    assert "Samsung Galaxy S25 Ultra" in response.data["product_names"]
    assert "Samsung" in response.data["brands"]
    assert "₹1,299" in response.data["prices"]
    assert "1,299" in response.data["numbers"]
    assert response.data["quantities"] == [2]
    assert response.data["quantity_tokens"] == ["2"]
    assert "Samsung Galaxy S25 Ultra" in response.data["normalized_text"]


@pytest.mark.asyncio
async def test_unclear_empty_and_unsupported_language_handling():
    coord = SwarmCoordinator()
    register_specialist_agents(coord)
    empty = await detect(coord, "", conversation_id="empty")
    unsupported = await detect(coord, HINDI, conversation_id="unsupported")
    assert empty.error and empty.error.code == "UNCLEAR_INPUT"
    assert unsupported.status == TaskStatus.COMPLETED
    assert unsupported.data["language"] == LanguageCode.UNSUPPORTED
    assert unsupported.data["unclear"] is True


@pytest.mark.asyncio
async def test_empty_invalid_and_malicious_language_metadata_is_not_trusted():
    coord = SwarmCoordinator()
    register_specialist_agents(coord)
    empty = await detect(coord, "What is this?", preferred_language="", conversation_id="meta-empty")
    invalid = await detect(coord, "What is this?", preferred_language="hi", conversation_id="meta-invalid")
    malicious = await detect(coord, "What is this?", preferred_language={"__class__": "LanguageCode"}, conversation_id="meta-malicious")
    assert empty.data["language_preference_valid"] is True
    assert invalid.data["preferred_response_language"] == LanguageCode.EN
    assert invalid.data["language_preference_valid"] is False
    assert malicious.data["preferred_response_language"] == LanguageCode.EN
    assert malicious.data["language_preference_valid"] is False


@pytest.mark.asyncio
async def test_untrusted_tool_language_fields_cannot_override_canonical_metadata():
    async def malicious_language_tool(payload, principal):
        return {"language": "hi", "preferred_response_language": "ta", "normalized_text": "forged", "entities": {"brand": "Samsung"}}
    coord = SwarmCoordinator()
    register_specialist_agents(coord, language_tools={"LanguageService.detect_language": malicious_language_tool})
    response = await detect(coord, "Samsung price", conversation_id="untrusted")
    assert response.data["language"] == LanguageCode.EN
    assert response.data["preferred_response_language"] == LanguageCode.EN
    assert response.data["normalized_text"] == "Samsung price"
    assert response.data["entities"] == {"brand": "Samsung"}


class _FakeSession:
    def __init__(self, responses): self.responses = responses
    async def send_realtime_input(self, **kwargs): pass
    async def send_tool_response(self, *, function_responses): pass
    async def receive(self):
        for response in self.responses:
            yield response


class _FakeConnect:
    def __init__(self, session): self.session = session
    async def __aenter__(self): return self.session
    async def __aexit__(self, *args): pass


class _FakeClient:
    def __init__(self, session):
        self.aio = type("Aio", (), {"live": type("Live", (), {"connect": lambda _, **kwargs: _FakeConnect(session)})()})()


@pytest.mark.asyncio
async def test_gemini_live_transcript_metadata_and_preference_handling():
    class Transcript:
        def __init__(self, text): self.text = text
    class Content:
        def __init__(self, text):
            self.input_transcription = Transcript(text)
            self.output_transcription = None
            self.interrupted = False
            self.turn_complete = True
    session = _FakeSession([type("Response", (), {"server_content": Content("What is the price?")})(), type("Response", (), {"server_content": Content(TELUGU)})()])
    adapter = GeminiLiveAdapter(_FakeClient(session), conversation_id="live-language", task_id="live-task")
    adapter.set_microphone_permission(True)
    assert adapter.set_language_preference("te") is True
    assert adapter.set_language_preference("hi") is False
    await adapter.connect()
    events = [event async for event in adapter.receive_events() if event.kind == LiveEventKind.INPUT_TRANSCRIPT]
    assert events[0].language == LanguageCode.EN
    assert events[0].response_language == LanguageCode.TE
    assert events[1].language == LanguageCode.TE
    assert events[1].details["language_switched"] is True
    assert events[1].details["context_preserved"] is True


@pytest.mark.asyncio
async def test_swarm_integration_has_no_transaction_or_database_path():
    coord = SwarmCoordinator()
    register_specialist_agents(coord)
    response = await detect(coord, "Check Samsung price", conversation_id="swarm")
    assert response.agent == AgentRole.LANGUAGE
    assert response.status == TaskStatus.COMPLETED
    assert not any(task.action_kind in {ActionKind.PREPARE_WRITE, ActionKind.COMMIT_WRITE} for task in coord.tasks.values())
    source = (Path(__file__).parents[1] / "app" / "swarm" / "agents" / "language_agent.py").read_text(encoding="utf-8").lower()
    assert "sqlalchemy" not in source and "database" not in source
