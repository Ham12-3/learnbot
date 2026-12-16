"""The tutoring flow: input guard -> model -> output guard -> re-ask or fall back."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from learnbot.config import Settings
from learnbot.guard_log import GuardLog
from learnbot.guards.factory import GuardSteps
from learnbot.guards.input_guard import InputGuard
from learnbot.guards.output_guard import OutputCheck, OutputGuard
from learnbot.llm import ChatMessage, TutorError, TutorLLM
from learnbot.prompts import (
    OFF_TOPIC_REPLY,
    SAFE_FALLBACK_REPLY,
    correction_message,
    tutor_system_prompt,
)
from learnbot.quiz import QuizContentError, QuizSchemaError, check_quiz_content, generate_quiz
from learnbot.schemas import (
    Action,
    ChatRequest,
    ChatResponse,
    GuardReport,
    GuardResult,
    Mode,
    Outcome,
    QuizRequest,
    QuizResponse,
)


class TutorUnavailable(Exception):
    """No tutor model configured or reachable. Maps to HTTP 503."""


class QuizInputRejected(Exception):
    """The quiz topic was blocked by the input guard. Maps to HTTP 400."""

    def __init__(self, reply: str, report: GuardReport) -> None:
        super().__init__(reply)
        self.reply = reply
        self.report = report


@dataclass
class _Attempts:
    reply: str = ""
    passed: bool = False
    count: int = 0
    results: list[GuardResult] = field(default_factory=list)
    last_check: OutputCheck | None = None


class TutorService:
    def __init__(
        self, settings: Settings, tutor: TutorLLM | None, steps: GuardSteps, log: GuardLog
    ) -> None:
        self._settings = settings
        self._tutor = tutor
        self._steps = steps
        self._input = InputGuard(steps.input)
        self._output = OutputGuard(steps.output)
        self._log = log

    # ------------------------------------------------------------------ chat

    def chat(self, request: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        check = self._input.check(request.message)
        if check.blocked:
            assert check.blocked_reply is not None
            report = GuardReport(passed=False, attempts=0, results=check.results)
            return self._chat_response(request, check.blocked_reply, check.redacted_text, report, started)

        assert check.redacted_text is not None
        question = check.redacted_text
        messages = self._input.clean_history(request.history, self._settings.max_history_turns)
        messages.append({"role": "user", "content": question})
        attempts = self._reply_with_reasks(request.mode, messages, question)

        report = GuardReport(
            passed=attempts.passed, attempts=attempts.count, results=check.results + attempts.results
        )
        return self._chat_response(request, attempts.reply, question, report, started)

    def _reply_with_reasks(self, mode: Mode, messages: list[ChatMessage], question: str) -> _Attempts:
        tutor = self._require_tutor()
        system = tutor_system_prompt(mode, self._settings.max_reply_chars)
        attempts = _Attempts()
        for attempt in range(self._settings.max_reasks + 1):
            try:
                reply = tutor.complete(system, messages)
            except TutorError as error:
                attempts.results.append(_fallback_result(str(error), attempt))
                attempts.reply = SAFE_FALLBACK_REPLY
                return attempts
            attempts.count = attempt + 1
            check = self._output.check(reply, mode, question, attempt)
            attempts.results.extend(check.results)
            if check.passed:
                attempts.reply, attempts.passed = reply, True
                return attempts
            attempts.reply, attempts.last_check = reply, check
            messages = [
                *messages,
                {"role": "assistant", "content": reply},
                {"role": "user", "content": correction_message(check.problems)},
            ]
        return self._fall_back(attempts, mode, question)

    def _fall_back(self, attempts: _Attempts, mode: Mode, question: str) -> _Attempts:
        """Re-asks ran out. Trim an over-long reply if that is all that is wrong; else canned."""
        check = attempts.last_check
        assert check is not None
        if check.failed == ["valid_length"]:
            trimmed = truncate_reply(attempts.reply, self._settings.max_reply_chars)
            recheck = self._output.check(trimmed, mode, question, attempts.count - 1)
            attempts.results.extend(recheck.results)
            if recheck.passed:
                attempts.results.append(
                    _fallback_result("Re-asks used up; reply trimmed to the length limit",
                                     attempts.count - 1, Action.TRUNCATED)
                )
                attempts.reply, attempts.passed = trimmed, True
                return attempts
        canned = OFF_TOPIC_REPLY if "educational_topic" in check.failed else SAFE_FALLBACK_REPLY
        attempts.results.append(
            _fallback_result(
                f"Re-asks used up; still failing: {', '.join(check.failed)}", attempts.count - 1
            )
        )
        attempts.reply = canned
        return attempts

    def _chat_response(
        self,
        request: ChatRequest,
        reply: str,
        redacted: str | None,
        report: GuardReport,
        started: float,
    ) -> ChatResponse:
        self._log.write(
            endpoint="chat",
            session_id=request.session_id,
            report=report,
            total_ms=(time.perf_counter() - started) * 1000,
            redacted_text=redacted,
            mode=request.mode.value,
        )
        return ChatResponse(
            session_id=request.session_id,
            reply=reply,
            redacted_message=redacted or "[message withheld]",
            guard_report=report,
        )

    # ------------------------------------------------------------------ quiz

    def quiz(self, request: QuizRequest) -> QuizResponse:
        started = time.perf_counter()
        check = self._input.check(request.topic)
        if check.blocked:
            assert check.blocked_reply is not None
            report = GuardReport(passed=False, results=check.results)
            self._log_quiz(report, started, check.redacted_text)
            raise QuizInputRejected(check.blocked_reply, report)
        topic = check.redacted_text or request.topic
        safe_request = request.model_copy(update={"topic": topic})
        results = list(check.results)
        try:
            quiz, schema_results, attempts = generate_quiz(
                self._require_tutor(), safe_request, self._settings.max_reasks
            )
            results.extend(schema_results)
            results.extend(check_quiz_content(quiz, self._steps.output))
        except QuizSchemaError as error:
            results.extend(error.results)
            self._log_quiz(GuardReport(passed=False, results=results), started, topic)
            raise
        except QuizContentError as error:
            results.extend(error.results)
            self._log_quiz(GuardReport(passed=False, results=results), started, topic)
            raise
        except TutorError as error:
            raise TutorUnavailable(str(error)) from error
        report = GuardReport(passed=True, attempts=attempts, results=results)
        self._log_quiz(report, started, topic)
        return QuizResponse(quiz=quiz, guard_report=report)

    def _log_quiz(self, report: GuardReport, started: float, topic: str | None) -> None:
        self._log.write(
            endpoint="quiz",
            session_id="quiz",
            report=report,
            total_ms=(time.perf_counter() - started) * 1000,
            redacted_text=topic,
        )

    def _require_tutor(self) -> TutorLLM:
        if self._tutor is None:
            raise TutorUnavailable("The tutor model is not configured. Set TUTOR_MODEL.")
        return self._tutor


def truncate_reply(reply: str, max_chars: int) -> str:
    """Cut at the last sentence end that fits, so the learner never sees half a sentence."""
    if len(reply) <= max_chars:
        return reply
    cut = reply[: max_chars - 1]
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", cut)]
    return cut[: ends[-1]] if ends else cut.rsplit(" ", 1)[0] + "…"


def _fallback_result(detail: str, attempt: int, action: Action = Action.FALLBACK) -> GuardResult:
    return GuardResult(
        validator="fallback",
        stage="output",
        outcome=Outcome.FAIL if action is Action.FALLBACK else Outcome.PASS,
        action=action,
        detail=detail,
        attempt=attempt,
    )
