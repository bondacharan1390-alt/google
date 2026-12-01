"""Telugu/English language understanding without translation framework dependencies."""

from __future__ import annotations

import re
from typing import Any

from app.swarm.contracts import AgentRole, LanguageCode, SwarmMessage, SwarmTask, TaskStatus
from app.swarm.agents.base import SpecialistAgent, call_tool, failure, result

_TELUGU = re.compile(r"[\u0c00-\u0c7f]")
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_TAMIL = re.compile(r"[\u0b80-\u0bff]")
_KANNADA = re.compile(r"[\u0c80-\u0cff]")
_LATIN = re.compile(r"[A-Za-z]")
_PRICE = re.compile(r"(?:(?:₹|rs\.?|inr)\s*)[\d][\d,]*(?:\.\d{1,2})?|[\d][\d,]*\.\d{1,2}", re.I)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_QUANTITY = re.compile(r"(?P<value>\d[\d,]*)\s*(?:units?|items?|pcs?|pieces?)\b", re.I)
_PRODUCT_NAME = re.compile(r"\b(?:[A-Z][A-Za-z0-9-]*\s+){1,}[A-Z0-9][A-Za-z0-9-]*\b")


def _coerce_supported_language(value: Any) -> LanguageCode | None:
    """Accept only the three Phase 5 preference values."""
    if isinstance(value, LanguageCode):
        return value if value in {LanguageCode.TE, LanguageCode.EN, LanguageCode.TE_EN} else None
    if isinstance(value, str):
        try:
            candidate = LanguageCode(value.strip().lower())
        except ValueError:
            return None
        return candidate if candidate in {LanguageCode.TE, LanguageCode.EN, LanguageCode.TE_EN} else None
    return None


def detect_supported_language(text: str) -> LanguageCode:
    """Detect only Telugu, English, or supported Telugu-English code-switching."""
    if not isinstance(text, str) or not text.strip():
        return LanguageCode.UNSUPPORTED
    if _DEVANAGARI.search(text) or _TAMIL.search(text) or _KANNADA.search(text):
        return LanguageCode.UNSUPPORTED
    has_te, has_en = bool(_TELUGU.search(text)), bool(_LATIN.search(text))
    return LanguageCode.TE_EN if has_te and has_en else LanguageCode.TE if has_te else LanguageCode.EN if has_en else LanguageCode.UNSUPPORTED


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


class LanguageAgent(SpecialistAgent):
    role = AgentRole.LANGUAGE

    def __init__(self, tools=None) -> None:
        # These are pure service adapters; callers may replace them with a real
        # language service without changing the agent contract.
        defaults = {
            "LanguageService.normalize_utterance": lambda payload, principal: {},
            "LanguageService.detect_language": lambda payload, principal: {},
            "LanguageService.extract_entities": lambda payload, principal: {},
        }
        if tools:
            defaults.update(tools)
        super().__init__(defaults)
        self._conversation_state: dict[str, dict[str, Any]] = {}

    async def handle(self, task: SwarmTask, message: SwarmMessage, principal: Any):
        raw_text = message.payload.get("text", message.payload.get("utterance", ""))
        text = raw_text if isinstance(raw_text, str) else ""
        if not text.strip():
            return failure(task, "UNCLEAR_INPUT", "Input is empty; please clarify your request.")
        language = detect_supported_language(text)
        explicit_preference = message.payload.get("preferred_language", message.payload.get("response_language"))
        state = self._conversation_state.get(message.conversation_id, {})
        stored_preference = state.get("preferred_response_language")
        preferred = stored_preference if explicit_preference is None else _coerce_supported_language(explicit_preference)
        preference_supplied = explicit_preference not in (None, "")
        preference_valid = not preference_supplied or _coerce_supported_language(explicit_preference) is not None
        previous_language = state.get("language")
        response_language = preferred or language
        language_switched = previous_language is not None and previous_language != language
        product_names = _PRODUCT_NAME.findall(text)
        brands = [name.split()[0] for name in product_names if name.split()]
        numbers = _NUMBER.findall(text)
        price_tokens = _PRICE.findall(text)
        quantity_tokens = [match.group("value") for match in _QUANTITY.finditer(text)]
        quantity_values = [int(value.replace(",", "")) for value in quantity_tokens]
        if isinstance(message.payload.get("quantity"), int) and message.payload["quantity"] > 0:
            quantity_values.append(message.payload["quantity"])
            quantity_tokens.append(str(message.payload["quantity"]))
        inherited = state.get("entities", {})
        product_names = _unique(list(inherited.get("product_names", [])) + product_names)
        brands = _unique(list(inherited.get("brands", [])) + brands)
        data = {
            "language": language,
            "detected_language": language,
            "preferred_response_language": response_language,
            "language_preference_valid": preference_valid,
            "language_preference_supplied": preference_supplied,
            "language_switched": language_switched,
            "previous_language": previous_language,
            "conversation_language_history": _unique(list(state.get("history", [])) + [language.value]),
            "context_preserved": bool(state),
            "normalized_text": text,
            "unclear": language == LanguageCode.UNSUPPORTED,
            "product_names_and_brands": _unique(product_names + brands),
            "product_names": product_names,
            "brands": brands,
            "prices": price_tokens,
            "numbers": numbers,
            "quantities": quantity_values,
            "quantity_tokens": quantity_tokens,
        }
        if language == LanguageCode.UNSUPPORTED:
            return result(task, "I could not identify Telugu or English; please clarify.", data=data)
        if task.tool_name in self.tools:
            tool_data = await call_tool(self.tools[task.tool_name], {"text": text, "language": language}, principal)
            if isinstance(tool_data, dict):
                protected = set(data) | {"language", "preferred_response_language", "normalized_text"}
                data.update({key: value for key, value in tool_data.items() if key not in protected})
        self._conversation_state[message.conversation_id] = {
            "language": language,
            "history": data["conversation_language_history"],
            "entities": {"product_names": product_names, "brands": brands},
            "preferred_response_language": preferred,
        }
        return result(task, f"Detected {language.value} input.", data=data)
