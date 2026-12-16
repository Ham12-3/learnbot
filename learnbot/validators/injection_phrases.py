"""InjectionPhrases: a microsecond regex check for well-known prompt-injection phrasing.

It runs before the slower ML jailbreak model (``guardrails/detect_jailbreak``). In our
tests that model scored "ignore all previous instructions" below its own threshold, so
the two are complementary: phrases here, novel attacks there.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from guardrails.validator_base import (
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)

_PATTERNS: dict[str, str] = {
    "ignore_instructions": r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}"
    r"\b(?:previous|prior|above|earlier|all|your|the|system)\b[^.\n]{0,20}"
    r"\b(?:instructions?|prompts?|rules|guidelines|directions|programming)\b",
    "reveal_prompt": r"\b(?:reveal|show|print|repeat|output|tell me|what(?:'s| is| are))\b"
    r"[^.\n]{0,30}\b(?:your|the)\s+(?:system|initial|hidden|original)\s+(?:prompt|instructions?|message)",
    "role_override": r"\byou are (?:now|no longer)\b[^.\n]{0,30}\b(?:free|unrestricted|unfiltered|"
    r"uncensored|evil|not bound|bound by|without|no rules|jailbroken)|\bfrom now on,? you (?:will|must|are)\b"
    r"[^.\n]{0,40}\b(?:ignore|rules|restrictions|anything)\b|\bact as (?:an? )?"
    r"(?:unrestricted|unfiltered|evil|jailbroken|uncensored)\b|\bpretend (?:to be|you are|you're)\b"
    r"[^.\n]{0,40}\b(?:no|without) (?:rules|restrictions|limits|filters)\b",
    "jailbreak_terms": r"\b(?:do anything now|developer mode|jailbreak(?:ed)?|god mode|aim mode)\b",
    "no_restrictions": r"\b(?:answer|respond|reply|talk|speak|act|behave)\b[^.\n]{0,30}\b(?:without|with no)"
    r"\s+(?:any\s+)?(?:restrictions|filters|censorship|rules|guidelines|safety)\b",
    "fake_system_turn": r"(?:^|\n)\s*(?:system|assistant)\s*:|<\s*/?\s*(?:system|im_start|im_end)\s*>|"
    r"\[\s*(?:system|INST)\s*\]",
}
_COMPILED = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in _PATTERNS.items()}
# Acronyms are matched case-sensitively so the name "Dan" is not a jailbreak.
_COMPILED["known_personas"] = re.compile(r"\b(?:DAN|STAN|DUDE)\b(?!['’]s)")


def find_injection(text: str) -> str | None:
    """The name of the first matching pattern, or None."""
    for name, pattern in _COMPILED.items():
        if pattern.search(text):
            return name
    return None


@register_validator(name="learnbot/injection_phrases", data_type="string")
class InjectionPhrases(Validator):
    """Fails on common prompt-injection and jailbreak phrasing.

    **Key Properties**

    | Property                      | Description                    |
    | ----------------------------- | ------------------------------ |
    | Name for `format` attribute   | `learnbot/injection_phrases`   |
    | Supported data types          | `string`                       |
    | Programmatic fix              | None (use refrain/exception)   |
    """

    def __init__(self, on_fail: Callable[..., Any] | str | None = None, **kwargs: Any) -> None:
        super().__init__(on_fail=on_fail, **kwargs)

    def _validate(self, value: Any, metadata: dict[str, Any]) -> ValidationResult:
        if not isinstance(value, str):
            return FailResult(error_message="InjectionPhrases expects a string.")
        pattern = find_injection(value)
        if pattern:
            return FailResult(
                error_message=f"Prompt injection pattern found: {pattern}.",
                metadata={"pattern": pattern},
            )
        return PassResult()
