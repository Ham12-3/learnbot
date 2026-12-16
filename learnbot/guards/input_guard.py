"""Input guard: runs on the learner's message before anything reaches the model.

Order (cheapest first, stop at the first block):
1. injection_phrases   regex, microseconds       -> block
2. detect_pii          Presidio, contact details -> redact (fix)
3. personal_details    self-disclosed names, addresses -> redact (fix)
4. toxic_language      Detoxify on the redacted text -> block (refrain)
5. detect_jailbreak    local classifier          -> block (refrain)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from learnbot.guards.factory import InputSteps
from learnbot.guards.steps import GuardStep, run_step, skipped
from learnbot.llm import ChatMessage
from learnbot.prompts import INPUT_JAILBREAK_REPLY, INPUT_TOXIC_REPLY
from learnbot.schemas import GuardResult, HistoryMessage
from learnbot.validators.injection_phrases import find_injection


@dataclass
class InputCheck:
    redacted_text: str | None  # None when blocked before redaction ran
    blocked_reply: str | None = None
    results: list[GuardResult] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.blocked_reply is not None


class InputGuard:
    def __init__(self, steps: InputSteps) -> None:
        self._steps = steps

    def check(self, message: str) -> InputCheck:
        steps = self._steps
        check = InputCheck(redacted_text=None)

        if self._blocks(steps.injection, message, check, INPUT_JAILBREAK_REPLY):
            self._skip_rest(check, [steps.contact_pii, steps.personal_details, steps.toxicity, steps.jailbreak])
            return check

        text = self._redact_with(steps.contact_pii, message, check)
        text = self._redact_with(steps.personal_details, text, check)
        check.redacted_text = text

        if self._blocks(steps.toxicity, text, check, INPUT_TOXIC_REPLY):
            self._skip_rest(check, [steps.jailbreak])
            return check
        self._blocks(steps.jailbreak, text, check, INPUT_JAILBREAK_REPLY)
        return check

    def redact(self, text: str) -> str:
        """PII redaction only, for earlier turns of the conversation."""
        text = run_step(self._steps.contact_pii, text, {}).value
        return run_step(self._steps.personal_details, text, {}).value

    def clean_history(self, history: list[HistoryMessage], max_turns: int) -> list[ChatMessage]:
        """Redact earlier learner turns and drop any turn carrying an injection attempt.

        History comes from the client, so it is treated as untrusted as the new message.
        """
        recent = history[-max_turns * 2 :] if max_turns else []
        cleaned: list[ChatMessage] = []
        for turn in recent:
            if find_injection(turn.content):
                continue
            content = self.redact(turn.content) if turn.role == "user" else turn.content
            cleaned.append({"role": turn.role, "content": content})
        while cleaned and cleaned[0]["role"] != "user":
            cleaned.pop(0)  # the Messages API wants the conversation to open with the learner
        return cleaned

    @staticmethod
    def _blocks(step: GuardStep, text: str, check: InputCheck, reply: str) -> bool:
        run = run_step(step, text, {})
        assert run.result is not None
        check.results.append(run.result)
        if not run.passed:
            check.blocked_reply = reply
        return not run.passed

    @staticmethod
    def _redact_with(step: GuardStep, text: str, check: InputCheck) -> str:
        run = run_step(step, text, {})
        assert run.result is not None
        check.results.append(run.result)
        return run.value

    @staticmethod
    def _skip_rest(check: InputCheck, steps: list[GuardStep]) -> None:
        check.results.extend(skipped(step, "Skipped: message already blocked") for step in steps)
