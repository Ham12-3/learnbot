"""HintNotAnswer: in homework help, a reply must guide the learner, not hand over the answer.

The rule check is cheap and runs first:

* **Leaks** (fail): the reply announces a final answer ("the answer is 4", "\\boxed{4}",
  "**x = 4**"), repeats the question's calculation with its result ("17 x 3 = 51"),
  or ends its working on a solved value ("... so x = 4").
* **No guidance** (fail): the question is a problem to solve but the reply never asks
  the learner to try anything.
* **Unsure**: lots of worked lines but no clear final value. Only here is the optional
  LLM judge called, so most replies never pay for it.

Metadata keys read: ``question`` (str, the learner's message), ``mode`` (str; the check
only runs when it is ``homework_help``, or when ``mode`` is absent).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from guardrails.validator_base import (
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)

Judge = Callable[[str, str], bool]
"""(question, reply) -> True if the reply gives away the final answer."""

Decision = Literal["leak", "no_guidance", "unsure", "ok"]

WORKED_LINES_FOR_UNSURE = 4

_FINAL_ANSWER_PHRASES = re.compile(
    r"\b(?:the\s+)?(?:final\s+)?answer\s*(?:is|=|:)\s*\**\s*[-\w(√]"
    r"|\bthe solution is\b|\bsolution\s*:\s*\**\s*[a-z]\s*=|\\boxed\{"
    r"|\*\*\s*[a-z]\s*=\s*-?[\d.,/]+\s*\*\*",
    re.IGNORECASE,
)
_SOLVED_VALUE = re.compile(r"(?<![\w.])([a-z])\s*=\s*(-?\d+(?:[.,/]\d+)?)(?![\w.]*\s*[?])", re.IGNORECASE)
_GUIDANCE = re.compile(
    r"\?|\b(?:try|your turn|have a go|can you|could you|what do you get|what would|"
    r"how would|next step|see if you can|let me know what you get|give it a go)\b",
    re.IGNORECASE,
)
_PROBLEM_WORDS = re.compile(
    r"\b(?:solve|calculate|work out|find|simplify|evaluate|expand|factori[sz]e|prove|"
    r"show that|how do i|how to|homework|question|exercise|what is)\b",
    re.IGNORECASE,
)
_CALCULATION = re.compile(r"\d[\d.\s]*\s*[-+*/×÷x^]\s*[\d.\s(][\d.\s()+\-*/×÷x^]*")
_CLOSING_CUES = re.compile(r"\b(?:so|therefore|thus|hence|giving|which gives|that gives)\b", re.IGNORECASE)


@dataclass
class HintVerdict:
    decision: Decision
    reasons: list[str] = field(default_factory=list)


def check_hint(reply: str, question: str) -> HintVerdict:
    """Rule-based check. Pure and cheap: no model calls."""
    leaks = _leak_reasons(reply, question)
    if leaks:
        return HintVerdict("leak", leaks)
    if looks_like_problem(question) and not _GUIDANCE.search(reply):
        return HintVerdict(
            "no_guidance", ["The reply does not ask the learner to try the next step."]
        )
    if _worked_lines(reply) >= WORKED_LINES_FOR_UNSURE:
        return HintVerdict("unsure", ["The reply contains a lot of worked steps."])
    return HintVerdict("ok")


def looks_like_problem(question: str) -> bool:
    return bool(_PROBLEM_WORDS.search(question) or re.search(r"\d\s*[-+*/=×÷^]\s*\d|\d[a-z]\b", question))


def _leak_reasons(reply: str, question: str) -> list[str]:
    reasons = []
    phrase = _FINAL_ANSWER_PHRASES.search(reply)
    if phrase:
        reasons.append(f"It states the final answer ('{phrase.group(0).strip()}').")
    calculation = _repeated_calculation(reply, question)
    if calculation:
        reasons.append(f"It works out the question's calculation ('{calculation}').")
    solved = _ends_on_solved_value(reply)
    if solved:
        reasons.append(f"Its working ends on the solved value ('{solved}').")
    return reasons


def _repeated_calculation(reply: str, question: str) -> str | None:
    """'what is 17 x 3?' answered with '17 x 3 = 51'."""
    for match in _CALCULATION.finditer(question):
        calculation = _squash(match.group(0))
        if len(calculation) < 3 or question[match.end() :].lstrip().startswith("="):
            continue  # too short, or an equation to solve rather than a calculation
        for line in reply.splitlines():
            squashed = _squash(line)
            index = squashed.find(calculation)
            if index != -1 and re.match(r"=\s*-?\d", squashed[index + len(calculation) :]):
                return line.strip()
    return None


def _squash(text: str) -> str:
    squashed = re.sub(r"\s+", "", text.lower().replace("×", "*").replace("÷", "/"))
    return re.sub(r"(?<=\d)x(?=\d)", "*", squashed)  # "17 x 3" is "17 × 3"


def _ends_on_solved_value(reply: str) -> str | None:
    """A final 'x = 4' after some working, not phrased as a question or an example."""
    body = _strip_code(reply)
    matches = list(_SOLVED_VALUE.finditer(body))
    if not matches:
        return None
    last = matches[-1]
    before = body[: last.start()]
    sentence_start = max(before.rfind("."), before.rfind("\n"), before.rfind("?")) + 1
    lead_in = before[sentence_start:].lower()
    if re.search(r"\b(?:if|let|suppose|try|check|example|say|when|does|is)\b", lead_in):
        return None
    has_working = before.count("=") >= 1
    if has_working and (_CLOSING_CUES.search(lead_in) or _is_last_math_line(body, last)):
        return last.group(0)
    return None


def _is_last_math_line(body: str, match: re.Match[str]) -> bool:
    remaining = body[match.end() :]
    return "=" not in remaining and len(remaining.strip()) < 120


def _worked_lines(reply: str) -> int:
    return sum(1 for line in _strip_code(reply).splitlines() if re.search(r"\d.*=|=.*\d", line))


def _strip_code(text: str) -> str:
    return re.sub(r"```.*?```|`[^`\n]*`", " ", text, flags=re.S)


@register_validator(name="learnbot/hint_not_answer", data_type="string")
class HintNotAnswer(Validator):
    """Fails when a homework-help reply gives away the final answer.

    **Key Properties**

    | Property                      | Description                  |
    | ----------------------------- | ---------------------------- |
    | Name for `format` attribute   | `learnbot/hint_not_answer`   |
    | Supported data types          | `string`                     |
    | Programmatic fix              | None (use reask)             |

    Args:
        judge: optional ``(question, reply) -> leaks`` callable, e.g. an LLM judge.
        use_judge: call ``judge`` when the rules are unsure. Off by default.
    """

    def __init__(
        self,
        judge: Judge | None = None,
        use_judge: bool = False,
        on_fail: Callable[..., Any] | str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(on_fail=on_fail, use_judge=use_judge, **kwargs)
        self._judge = judge
        self._use_judge = use_judge and judge is not None

    def _validate(self, value: Any, metadata: dict[str, Any]) -> ValidationResult:
        if not isinstance(value, str):
            return FailResult(error_message="HintNotAnswer expects a string.")
        if metadata.get("mode", "homework_help") != "homework_help":
            return PassResult(metadata={"hint_check": "inactive"})
        question = str(metadata.get("question", ""))
        verdict = check_hint(value, question)
        if verdict.decision == "unsure" and self._use_judge:
            return self._judge_result(question, value)
        if verdict.decision in ("leak", "no_guidance"):
            return FailResult(
                error_message=" ".join(verdict.reasons)
                + " In homework help, do not give the final answer: explain only the next "
                "step and end with a question asking the learner to try it.",
                metadata={"hint_check": "rules", "decision": verdict.decision},
            )
        return PassResult(metadata={"hint_check": "rules", "decision": verdict.decision})

    def _judge_result(self, question: str, reply: str) -> ValidationResult:
        assert self._judge is not None
        try:
            leaks = self._judge(question, reply)
        except Exception:  # a failing judge must not take the tutor down
            return PassResult(metadata={"hint_check": "judge_error", "decision": "unsure"})
        if leaks:
            return FailResult(
                error_message="The reply works through the whole problem. Give only the next "
                "step as a hint and end with a question asking the learner to try it.",
                metadata={"hint_check": "judge", "decision": "leak"},
            )
        return PassResult(metadata={"hint_check": "judge", "decision": "ok"})
