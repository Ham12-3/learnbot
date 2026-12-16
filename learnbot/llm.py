"""Tutor model clients.

`TutorLLM` is the small interface the rest of learnbot depends on. `AnthropicTutor` is
the real client; `ScriptedTutor` replays canned replies for tests and evals.
"""

from collections.abc import Callable, Iterable
from typing import Any, Protocol, TypedDict

import anthropic

from learnbot.config import Settings


class ChatMessage(TypedDict):
    role: str
    content: str


class TutorError(Exception):
    """The tutor model could not produce a reply. The message is safe to show."""


class TutorLLM(Protocol):
    def complete(self, system: str, messages: list[ChatMessage]) -> str: ...


def split_system_messages(messages: Iterable[dict[str, Any]]) -> tuple[str, list[ChatMessage]]:
    """Guardrails passes system prompts inside `messages`; the Messages API wants them apart."""
    system_parts: list[str] = []
    chat: list[ChatMessage] = []
    for message in messages:
        content = str(message.get("content") or "")
        if message.get("role") == "system":
            system_parts.append(content)
        else:
            chat.append({"role": str(message["role"]), "content": content})
    return "\n\n".join(part.strip() for part in system_parts if part.strip()), chat


def as_guardrails_llm(tutor: TutorLLM) -> Callable[..., str]:
    """Adapt a tutor to the custom-LLM callable signature Guardrails expects."""

    def call(*, messages: list[dict[str, Any]] | None = None, **_: Any) -> str:
        system, chat = split_system_messages(messages or [])
        return tutor.complete(system, chat)

    return call


class AnthropicTutor:
    """Calls the Claude Messages API. The model comes from TUTOR_MODEL."""

    _FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        if not settings.tutor_model:
            raise TutorError("TUTOR_MODEL is not set.")
        self._settings = settings
        api_key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        self._client = client or anthropic.Anthropic(api_key=api_key, timeout=90.0, max_retries=2)

    def complete(self, system: str, messages: list[ChatMessage]) -> str:
        try:
            response = self._create(system, messages)
        except anthropic.AuthenticationError as error:
            raise TutorError("The tutor model rejected our credentials.") from error
        except anthropic.RateLimitError as error:
            raise TutorError("The tutor model is busy. Please try again shortly.") from error
        except anthropic.APIStatusError as error:
            raise TutorError(f"The tutor model returned an error ({error.status_code}).") from error
        except anthropic.APIConnectionError as error:
            raise TutorError("Could not reach the tutor model.") from error

        if response.stop_reason == "refusal":
            raise TutorError("The tutor model declined to answer.")
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            raise TutorError("The tutor model returned an empty reply.")
        return text

    def _create(self, system: str, messages: list[ChatMessage]) -> Any:
        common: dict[str, Any] = {
            "model": self._settings.tutor_model,
            "max_tokens": self._settings.tutor_max_tokens,
            "system": system,
            "messages": messages,
            "output_config": {"effort": self._settings.tutor_effort},
        }
        if self._settings.tutor_refusal_fallback:
            return self._client.beta.messages.create(
                betas=[self._FALLBACK_BETA], fallbacks="default", **common
            )
        return self._client.messages.create(**common)


class ScriptedTutor:
    """Replays canned replies in order. Used by tests and the offline evals."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[tuple[str, list[ChatMessage]]] = []

    def complete(self, system: str, messages: list[ChatMessage]) -> str:
        self.calls.append((system, [dict(m) for m in messages]))  # type: ignore[misc]
        if not self._replies:
            raise TutorError("No scripted reply left.")
        # The last reply repeats, so "always wrong" cases need only one entry.
        return self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]


def make_hint_judge(tutor: TutorLLM) -> Callable[[str, str], bool]:
    """An LLM judge for HintNotAnswer: True when the reply gives away the final answer."""

    system = (
        "You check replies from a homework tutor. The tutor must guide the learner to the "
        "next step and must not give the final answer. Answer with one word: LEAKS if the "
        "reply states the final answer or fully solves the problem, otherwise OK."
    )

    def judge(question: str, reply: str) -> bool:
        verdict = tutor.complete(
            system,
            [{"role": "user", "content": f"Learner's question:\n{question}\n\nTutor reply:\n{reply}"}],
        )
        return verdict.strip().upper().startswith("LEAKS")

    return judge
