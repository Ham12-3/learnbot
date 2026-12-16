"""Request and response models for the HTTP API."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, create_model, field_validator


class Mode(StrEnum):
    EXPLAIN = "explain"
    HOMEWORK_HELP = "homework_help"


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Outcome(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNVERIFIED = "unverified"
    SKIPPED = "skipped"


class Action(StrEnum):
    NONE = "none"
    REDACTED = "redacted"
    BLOCKED = "blocked"
    REASK = "reask"
    FALLBACK = "fallback"
    TRUNCATED = "truncated"
    EXCEPTION = "exception"


# ---------------------------------------------------------------- chat


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=4000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=100)
    mode: Mode = Mode.EXPLAIN


class GuardResult(BaseModel):
    """One validator run, as shown in guard_report."""

    validator: str
    stage: Literal["input", "output", "schema"]
    outcome: Outcome
    action: Action = Action.NONE
    detail: str = ""
    latency_ms: float = 0.0
    attempt: int = 0


class GuardReport(BaseModel):
    passed: bool
    attempts: int = 0
    results: list[GuardResult] = Field(default_factory=list)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    redacted_message: str = Field(
        description="The learner's message as the model saw it. Send this back as history."
    )
    guard_report: GuardReport


# ---------------------------------------------------------------- quiz


class QuizRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=200)
    difficulty: Difficulty = Difficulty.MEDIUM
    num_questions: int = Field(default=5, ge=1, le=10)


def _fixed_length(n: int, description: str, unique: bool = False) -> object:
    # guardrails-ai 0.11.0's re-ask example generator reads "maxItem" (not "maxItems")
    # and crashes when minItems > 2, so we supply that key as well.
    extra: dict[str, object] = {"maxItem": n}
    if unique:
        extra["uniqueItems"] = True
    return Field(min_length=n, max_length=n, description=description, json_schema_extra=extra)


class QuizQuestion(BaseModel):
    question: str = Field(min_length=1, description="The question text")
    options: list[str] = _fixed_length(4, "Exactly four different answer options", unique=True)
    correct_option_index: int = Field(ge=0, le=3, description="Index (0-3) of the correct option")
    explanation: str = Field(min_length=1, description="One or two sentences on why it is right")

    @field_validator("options")
    @classmethod
    def options_are_distinct(cls, options: list[str]) -> list[str]:
        normalised = {option.strip().casefold() for option in options}
        if len(normalised) != len(options) or any(not option.strip() for option in options):
            raise ValueError("options must be four distinct, non-empty strings")
        return options


class Quiz(BaseModel):
    topic: str
    difficulty: Difficulty
    questions: list[QuizQuestion]


def quiz_model_for(num_questions: int) -> type[BaseModel]:
    """A Quiz schema that pins the number of questions, for Guardrails to enforce."""
    return create_model(
        "Quiz",
        __base__=Quiz,
        questions=(list[QuizQuestion], _fixed_length(num_questions, "The quiz questions")),
    )


class QuizResponse(BaseModel):
    quiz: Quiz
    guard_report: GuardReport
