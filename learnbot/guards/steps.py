"""Run one validator through a Guardrails Guard and turn the result into a GuardResult.

Each step gets a fresh, single-validator Guard per call. That keeps Guard history (which
holds the text) private to one request, gives an exact per-validator latency, and lets
the pipelines stop early: cheap checks run first and expensive ones only if needed.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from guardrails import Guard
from guardrails.validator_base import FailResult, Validator

from learnbot.schemas import Action, GuardResult, Outcome

Stage = Literal["input", "output"]


@dataclass(frozen=True)
class GuardStep:
    """A validator plus what learnbot does when it fails."""

    name: str
    validator: Validator
    stage: Stage
    fail_action: Action


@dataclass
class StepRun:
    passed: bool
    value: str  # the fixed text for "fix" validators, otherwise the input
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    result: GuardResult | None = None


def run_step(step: GuardStep, value: str, metadata: dict[str, Any], attempt: int = 0) -> StepRun:
    guard = Guard(name=f"learnbot-{step.name}", history_max_length=1).use(step.validator)
    started = time.perf_counter()
    outcome = guard.validate(value, metadata=metadata)
    latency_ms = (time.perf_counter() - started) * 1000
    validation = guard.history.last.iterations.last.validator_logs[0].validation_result
    result_metadata = dict(validation.metadata or {}) if validation else {}

    if validation is not None and validation.outcome == "fail":
        assert isinstance(validation, FailResult)
        fixed = outcome.validated_output if isinstance(outcome.validated_output, str) else value
        run = StepRun(False, fixed, validation.error_message or "", result_metadata)
        detail = _fail_detail(step, validation, value, fixed)
        run.result = _result(step, Outcome.FAIL, step.fail_action, detail, latency_ms, attempt)
        return run

    outcome_kind = Outcome.UNVERIFIED if result_metadata.get("maths_status") == "unverified" else Outcome.PASS
    run = StepRun(True, value, "", result_metadata)
    run.result = _result(step, outcome_kind, Action.NONE, _pass_detail(result_metadata), latency_ms, attempt)
    return run


def skipped(step: GuardStep, reason: str, attempt: int = 0) -> GuardResult:
    return _result(step, Outcome.SKIPPED, Action.NONE, reason, 0.0, attempt)


def _result(
    step: GuardStep, outcome: Outcome, action: Action, detail: str, latency_ms: float, attempt: int
) -> GuardResult:
    return GuardResult(
        validator=step.name,
        stage=step.stage,
        outcome=outcome,
        action=action,
        detail=detail,
        latency_ms=round(latency_ms, 1),
        attempt=attempt,
    )


def _fail_detail(step: GuardStep, validation: FailResult, original: str, fixed: str) -> str:
    # Never echo input text into the report: PII and toxic text stay out of it.
    if step.stage == "input":
        metadata = validation.metadata or {}
        if "redacted" in metadata:
            return "Redacted: " + ", ".join(metadata["redacted"])
        already = set(re.findall(r"<([A-Z_]+)>", original))
        placeholders = sorted(set(re.findall(r"<([A-Z_]+)>", fixed)) - already)
        if step.fail_action is Action.REDACTED and placeholders:
            return "Redacted: " + ", ".join(placeholders)
        if "pattern" in metadata:
            return f"Matched pattern: {metadata['pattern']}"
        return f"{step.name} check failed"
    return (validation.error_message or "")[:300]


def _pass_detail(metadata: dict[str, Any]) -> str:
    status = metadata.get("maths_status")
    if status == "unverified":
        return f"Could not verify {metadata.get('unverified', 0)} maths statement(s)"
    if status == "verified":
        return f"Checked {metadata.get('checked', 0)} maths statement(s)"
    if metadata.get("hint_check") == "inactive":
        return "Only active in homework_help mode"
    if metadata.get("hint_check") == "judge":
        return "LLM judge: ok"
    return metadata.get("detail", "")
