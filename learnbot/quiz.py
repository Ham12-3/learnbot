"""Quiz generation: Guardrails keeps the model's JSON on the Quiz schema, re-asking on failure."""

from __future__ import annotations

import time
from typing import Any

from guardrails import Guard, OnFailAction
from pydantic import Field, ValidationError, create_model

from learnbot.guards.factory import OutputSteps
from learnbot.guards.steps import run_step
from learnbot.llm import TutorError, TutorLLM, as_guardrails_llm
from learnbot.prompts import QUIZ_SYSTEM_PROMPT, quiz_user_prompt
from learnbot.schemas import (
    Action,
    GuardResult,
    Outcome,
    Quiz,
    QuizQuestion,
    QuizRequest,
)
from learnbot.validators.distinct_options import DistinctOptions


class QuizSchemaError(Exception):
    """The model never produced a valid quiz, even after re-asks. Maps to HTTP 502."""

    def __init__(self, message: str, results: list[GuardResult] | None = None) -> None:
        super().__init__(message)
        self.results = results or []


class QuizContentError(Exception):
    """The quiz parsed but failed a content check (off-topic or toxic). Maps to HTTP 422."""

    def __init__(self, message: str, results: list[GuardResult] | None = None) -> None:
        super().__init__(message)
        self.results = results or []


def guarded_quiz_model(num_questions: int) -> type[Quiz]:
    """The schema Guardrails enforces: Quiz, plus a pinned length and distinct options."""
    question_model = create_model(
        "QuizQuestion",
        __base__=QuizQuestion,
        options=(
            list[str],
            Field(
                min_length=4,
                max_length=4,
                description="Exactly four different answer options",
                json_schema_extra={
                    "maxItem": 4,  # see schemas._fixed_length
                    "uniqueItems": True,
                    "validators": [DistinctOptions(on_fail=OnFailAction.REASK)],
                },
            ),
        ),
    )
    return create_model(
        "Quiz",
        __base__=Quiz,
        questions=(
            list[question_model],  # type: ignore[valid-type]
            Field(
                min_length=num_questions,
                max_length=num_questions,
                json_schema_extra={"maxItem": num_questions},
            ),
        ),
    )


def generate_quiz(
    tutor: TutorLLM, request: QuizRequest, max_reasks: int
) -> tuple[Quiz, list[GuardResult], int]:
    """Returns (quiz, schema results per attempt, attempts). Raises QuizSchemaError."""
    guard = Guard.for_pydantic(guarded_quiz_model(request.num_questions))
    messages = [
        {"role": "system", "content": QUIZ_SYSTEM_PROMPT},
        {"role": "user", "content": quiz_user_prompt(request.topic, request.difficulty, request.num_questions)},
    ]
    started = time.perf_counter()
    try:
        outcome = guard(as_guardrails_llm(tutor), messages=messages, num_reasks=max_reasks)
    except TutorError:
        raise
    except Exception as error:  # Guardrails wraps LLM errors; unwrap ours
        cause = _find_cause(error, TutorError)
        if cause is not None:
            raise cause from error
        raise QuizSchemaError("Quiz generation failed.", _schema_results(guard, 0.0)) from error
    elapsed_ms = (time.perf_counter() - started) * 1000

    results = _schema_results(guard, elapsed_ms)
    if not outcome.validation_passed or not isinstance(outcome.validated_output, dict):
        raise QuizSchemaError("The quiz did not match the schema after all re-asks.", results)
    try:
        quiz = Quiz.model_validate(outcome.validated_output)
    except ValidationError as error:
        raise QuizSchemaError("The quiz did not match the schema.", results) from error
    return quiz, results, len(results)


def check_quiz_content(quiz: Quiz, steps: OutputSteps) -> list[GuardResult]:
    """Run the output toxicity and topic checks on the quiz text. Raises QuizContentError."""
    text = "\n".join(
        f"{q.question} {' '.join(q.options)} {q.explanation}" for q in quiz.questions
    )
    results: list[GuardResult] = []
    for step in (steps.toxicity, steps.educational_topic):
        run = run_step(step, text, {})
        assert run.result is not None
        if not run.passed:
            run.result.action = Action.EXCEPTION
            results.append(run.result)
            raise QuizContentError(step.name, results)
        results.append(run.result)
    return results


def _schema_results(guard: Guard, elapsed_ms: float) -> list[GuardResult]:
    iterations = list(guard.history.last.iterations) if guard.history.length else []
    results = []
    for index, iteration in enumerate(iterations):
        failed = bool(iteration.reasks) or iteration.status == "fail" or iteration.error is not None
        last = index == len(iterations) - 1
        results.append(
            GuardResult(
                validator="quiz_schema",
                stage="schema",
                outcome=Outcome.FAIL if failed else Outcome.PASS,
                action=(Action.EXCEPTION if last else Action.REASK) if failed else Action.NONE,
                detail=_iteration_detail(iteration) if failed else "Matches the Quiz schema",
                latency_ms=round(elapsed_ms / max(len(iterations), 1), 1),
                attempt=index,
            )
        )
    return results


def _iteration_detail(iteration: Any) -> str:
    messages = []
    for reask in iteration.reasks or []:
        for fail in getattr(reask, "fail_results", None) or []:
            messages.append(str(fail.error_message))
        if not getattr(reask, "fail_results", None):
            messages.append(type(reask).__name__)
    return "; ".join(messages)[:300] or "Output did not match the schema"


def _find_cause(error: BaseException, kind: type[BaseException]) -> BaseException | None:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, kind):
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None
