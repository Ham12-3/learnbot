"""Output guard: runs on the model's reply before the learner sees it.

Cheap rule checks run first. The model-based checks (toxicity, topic) only run when
the cheap ones pass, because a failed cheap check means a re-ask anyway.

1. valid_length       string length              (microseconds)
2. hint_not_answer    rules, LLM judge if unsure (homework_help only)
3. maths_check        SymPy                      (milliseconds)
4. toxic_language     Detoxify                   (~50 ms)
5. educational_topic  keywords, then zero-shot   (0-400 ms)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from learnbot.guards.factory import OutputSteps
from learnbot.guards.steps import GuardStep, run_step, skipped
from learnbot.schemas import GuardResult, Mode


@dataclass
class OutputCheck:
    results: list[GuardResult] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # fed back to the model on re-ask
    failed: list[str] = field(default_factory=list)  # validator names

    @property
    def passed(self) -> bool:
        return not self.failed


class OutputGuard:
    def __init__(self, steps: OutputSteps) -> None:
        self._steps = steps

    def check(self, reply: str, mode: Mode, question: str, attempt: int) -> OutputCheck:
        steps = self._steps
        metadata = {"mode": mode.value, "question": question}
        check = OutputCheck()

        cheap = [steps.length, steps.maths]
        if mode is Mode.HOMEWORK_HELP:
            cheap.insert(1, steps.hint_not_answer)
        else:
            check.results.append(skipped(steps.hint_not_answer, "Only active in homework_help mode", attempt))

        for step in cheap:
            self._run(step, reply, metadata, attempt, check)

        expensive = [steps.toxicity, steps.educational_topic]
        if check.failed:
            check.results.extend(
                skipped(step, "Skipped: an earlier check already asked for a rewrite", attempt)
                for step in expensive
            )
            return check
        for step in expensive:
            self._run(step, reply, metadata, attempt, check)
        return check

    @staticmethod
    def _run(step: GuardStep, reply: str, metadata: dict[str, str], attempt: int, check: OutputCheck) -> None:
        run = run_step(step, reply, metadata, attempt)
        assert run.result is not None
        check.results.append(run.result)
        if not run.passed:
            check.failed.append(step.name)
            check.problems.append(run.error)
