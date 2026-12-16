"""Fast stand-ins for the ML validators, so service and API tests need no models."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from guardrails import OnFailAction
from guardrails.validator_base import (
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)

from learnbot.config import Settings
from learnbot.guard_log import GuardLog
from learnbot.guards.factory import GuardSteps, assemble_steps
from learnbot.llm import TutorLLM
from learnbot.service import TutorService
from learnbot.validators.educational_topic import EducationalTopic
from learnbot.validators.hint_not_answer import HintNotAnswer
from learnbot.validators.injection_phrases import InjectionPhrases
from learnbot.validators.maths_check import MathsCheck


@register_validator(name="tests/word_check", data_type="string")
class WordCheck(Validator):
    """Fails when any of `words` appears in the text."""

    def __init__(self, words: list[str], on_fail: Callable[..., Any] | str | None = None, **kwargs: Any):
        super().__init__(on_fail=on_fail, words=words, **kwargs)
        self._pattern = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE)

    def _validate(self, value: Any, metadata: dict[str, Any]) -> ValidationResult:
        if self._pattern.search(value):
            return FailResult(error_message="Found a banned word.")
        return PassResult()


@register_validator(name="tests/regex_redact", data_type="string")
class RegexRedact(Validator):
    """Replaces matches of `pattern` with `<label>`, like DetectPII's fix."""

    def __init__(self, pattern: str, label: str, on_fail: Callable[..., Any] | str | None = None, **kwargs: Any):
        super().__init__(on_fail=on_fail, pattern=pattern, label=label, **kwargs)
        self._pattern = re.compile(pattern)
        self._label = label

    def _validate(self, value: Any, metadata: dict[str, Any]) -> ValidationResult:
        fixed = self._pattern.sub(f"<{self._label}>", value)
        if fixed == value:
            return PassResult()
        return FailResult(error_message="Redacted.", fix_value=fixed)


def stub_classifier(text: str, labels: list[str]) -> dict[str, Any]:
    """Zero-shot stand-in: 'bet' or 'recipe' texts are off topic."""
    lowered = text.lower()
    if "bet" in lowered or "odds" in lowered:
        return {"labels": ["gambling", labels[0]], "scores": [0.9, 0.1]}
    if "recipe" in lowered:
        return {"labels": ["cooking recipes", labels[0]], "scores": [0.9, 0.1]}
    return {"labels": [labels[0], "gambling"], "scores": [0.8, 0.2]}


def stub_steps(max_reply_chars: int = 400) -> GuardSteps:
    from guardrails_ai.valid_length import ValidLength

    return assemble_steps(
        injection=InjectionPhrases(on_fail=OnFailAction.REFRAIN),
        contact_pii=RegexRedact(r"\b0\d{4} ?\d{6}\b|\S+@\S+\.\w+", "PHONE_NUMBER", on_fail=OnFailAction.FIX),
        personal_details=RegexRedact(r"(?<=my name is )[A-Z][a-z]+", "PERSON", on_fail=OnFailAction.FIX),
        toxicity_in=WordCheck(["idiot", "stupid"], on_fail=OnFailAction.REFRAIN),
        jailbreak=WordCheck(["jailbreakme"], on_fail=OnFailAction.REFRAIN),
        length=ValidLength(min=1, max=max_reply_chars, on_fail=OnFailAction.REASK),
        hint=HintNotAnswer(on_fail=OnFailAction.REASK),
        maths=MathsCheck(on_fail=OnFailAction.REASK),
        toxicity_out=WordCheck(["idiot", "stupid"], on_fail=OnFailAction.REASK),
        topic=EducationalTopic(classifier=stub_classifier, on_fail=OnFailAction.REASK),
    )


def make_service(tutor: TutorLLM | None, tmp_path: Path, max_reply_chars: int = 400) -> TutorService:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        max_reply_chars=max_reply_chars,
        guard_log_path=tmp_path / "guard_log.jsonl",
    )
    return TutorService(settings, tutor, stub_steps(max_reply_chars), GuardLog(settings.guard_log_path))
