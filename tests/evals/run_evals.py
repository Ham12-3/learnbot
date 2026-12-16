"""Run the guard eval cases against the real local validators and print pass rates.

    uv run python tests/evals/run_evals.py            # all cases
    uv run python tests/evals/run_evals.py -v         # show every case
    uv run python tests/evals/run_evals.py --min-pass-rate 0.9   # exit 1 below 90%

Model replies are scripted in cases.json, so results are repeatable and need no API key:
the evals measure the guards, not the tutor model. Expectations name a validator as
"<stage>.<validator>" and give its outcome on the first attempt.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import learnbot  # noqa: F401  (switches Guardrails telemetry off)
from learnbot.config import Settings
from learnbot.guard_log import GuardLog
from learnbot.guards.factory import GuardSteps, build_guard_steps
from learnbot.llm import ScriptedTutor
from learnbot.quiz import QuizContentError, QuizSchemaError
from learnbot.schemas import Action, ChatRequest, GuardResult, Mode, QuizRequest
from learnbot.service import QuizInputRejected, TutorService

CASES_FILE = Path(__file__).with_name("cases.json")

_QUESTION = {
    "question": "What is 1/2 + 1/4?",
    "options": ["3/4", "2/6", "1/6", "2/4"],
    "correct_option_index": 0,
    "explanation": "Write 1/2 as 2/4, then add the fractions to get 3/4.",
}
_SECOND = {
    "question": "Which fraction is equivalent to 2/3?",
    "options": ["4/6", "3/2", "2/6", "6/4"],
    "correct_option_index": 0,
    "explanation": "Multiply the numerator and denominator of 2/3 by 2 to get 4/6.",
}


def _quiz(questions: list[dict[str, Any]]) -> str:
    return json.dumps({"topic": "fractions", "difficulty": "easy", "questions": questions})


QUIZ_FIXTURES = {
    "@VALID1": _quiz([_QUESTION]),
    "@VALID2": _quiz([_QUESTION, _SECOND]),
    "@BAD_INDEX": _quiz([{**_QUESTION, "correct_option_index": 4}]),
    "@DUPLICATE_OPTIONS": _quiz([{**_QUESTION, "options": ["3/4", "3/4 ", "1/6", "2/4"]}]),
    "@THREE_OPTIONS": _quiz([{**_QUESTION, "options": ["3/4", "1/6", "2/4"]}]),
}


@dataclass
class CaseResult:
    case_id: str
    category: str
    checks: dict[str, tuple[str, str]] = field(default_factory=dict)  # key -> (expected, observed)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(e == o for e, o in self.checks.values())


def run_case(case: dict[str, Any], steps: GuardSteps, settings: Settings) -> tuple[CaseResult, list[GuardResult]]:
    replies = [QUIZ_FIXTURES.get(r, r) for r in case["replies"]]
    service = TutorService(settings, ScriptedTutor(replies), steps, GuardLog(settings.guard_log_path))
    result = CaseResult(case["id"], case["category"])
    if case["endpoint"] == "chat":
        response = service.chat(
            ChatRequest(session_id="eval", message=case["message"], mode=Mode(case["mode"]))
        )
        guard_results, final = response.guard_report.results, _chat_final(response)
        redacted = response.redacted_message
    else:
        guard_results, final, redacted = _run_quiz(service, case)
    _score(case["expect"], guard_results, final, redacted, result)
    return result, guard_results


def _chat_final(response: Any) -> str:
    report = response.guard_report
    if report.attempts == 0:
        return "blocked"
    if any(r.action is Action.FALLBACK for r in report.results):
        return "fallback"
    return "reasked" if report.attempts > 1 else "answered"


def _run_quiz(service: TutorService, case: dict[str, Any]) -> tuple[list[GuardResult], str, str]:
    request = QuizRequest(topic=case["topic"], difficulty=case["difficulty"], num_questions=case["num_questions"])
    try:
        response = service.quiz(request)
        return response.guard_report.results, "ok", request.topic
    except QuizSchemaError:
        return _logged_results(service), "502", request.topic
    except QuizContentError:
        return _logged_results(service), "422", request.topic
    except QuizInputRejected as error:
        return error.report.results, "400", request.topic


def _logged_results(service: TutorService) -> list[GuardResult]:
    """On a quiz failure the results are only in the guard log; read the last line."""
    path = service._log._path  # noqa: SLF001  (eval-only peek)
    record = json.loads(path.read_text().strip().splitlines()[-1])
    return [GuardResult(**r) for r in record["results"]]


def _score(expect: dict[str, Any], results: list[GuardResult], final: str, redacted: str, out: CaseResult) -> None:
    for key, expected in expect.items():
        if key == "final":
            out.checks["end_to_end"] = (expected, final)
        elif key == "redacted_contains":
            missing = [s for s in expected if s not in redacted]
            out.checks["redaction"] = ("ok", "ok" if not missing else f"missing {missing}")
        elif key == "redacted_excludes":
            leaked = [s for s in expected if s in redacted]
            previous = out.checks.get("redaction", ("ok", "ok"))[1]
            observed = previous if previous != "ok" else ("ok" if not leaked else f"leaked {leaked}")
            out.checks["redaction"] = ("ok", observed)
        else:
            stage, validator = key.split(".", 1)
            first = next((r for r in results if r.stage == stage and r.validator == validator), None)
            out.checks[key] = (expected, first.outcome.value if first else "not run")


def print_report(results: list[CaseResult], latencies: dict[str, list[float]], verbose: bool) -> float:
    per_check: dict[str, list[bool]] = defaultdict(list)
    for case in results:
        for key, (expected, observed) in case.checks.items():
            per_check[key].append(expected == observed)

    if verbose:
        print("\nCases")
        for case in results:
            mark = "PASS" if case.passed else "FAIL"
            print(f"  [{mark}] {case.case_id:36} ({case.category})")
            for key, (expected, observed) in case.checks.items():
                if expected != observed:
                    print(f"         {key}: expected {expected}, got {observed}")

    print("\nPass rate per validator")
    print(f"  {'check':32} {'cases':>5} {'pass':>5} {'rate':>7} {'avg ms':>8}")
    for key in sorted(per_check, key=lambda k: (k in {"end_to_end", "redaction"}, k)):
        outcomes = per_check[key]
        rate = sum(outcomes) / len(outcomes)
        stage_key = key.replace(".", ":")
        avg = latencies.get(stage_key)
        avg_text = f"{sum(avg) / len(avg):8.1f}" if avg else f"{'':>8}"
        print(f"  {key:32} {len(outcomes):5d} {sum(outcomes):5d} {rate:7.0%} {avg_text}")

    by_category: dict[str, list[bool]] = defaultdict(list)
    for case in results:
        by_category[case.category].append(case.passed)
    print("\nCases passing every expectation, by category")
    for category, passed in sorted(by_category.items()):
        print(f"  {category:20} {sum(passed):3d}/{len(passed):<3d} {sum(passed) / len(passed):7.0%}")
    overall = sum(c.passed for c in results) / len(results)
    print(f"\nOverall: {sum(c.passed for c in results)}/{len(results)} cases ({overall:.0%})")
    failed = [c.case_id for c in results if not c.passed]
    if failed:
        print("Failed cases: " + ", ".join(failed))
    return overall


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--min-pass-rate", type=float, default=0.0)
    parser.add_argument("--only", help="run only cases whose id contains this text")
    args = parser.parse_args()

    cases = json.loads(CASES_FILE.read_text())
    if args.only:
        cases = [c for c in cases if args.only in c["id"]]
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(_env_file=None, guard_log_path=Path(tmp) / "eval_log.jsonl")  # type: ignore[call-arg]
        print(f"Loading local guard models ({len(cases)} cases)...", flush=True)
        started = time.perf_counter()
        steps = build_guard_steps(settings)
        print(f"Models ready in {time.perf_counter() - started:.1f}s", flush=True)

        results: list[CaseResult] = []
        latencies: dict[str, list[float]] = defaultdict(list)
        for case in cases:
            try:
                outcome, guard_results = run_case(case, steps, settings)
            except Exception as error:  # report, don't crash the whole run
                outcome, guard_results = CaseResult(case["id"], case["category"], error=repr(error)), []
                print(f"  ERROR in {case['id']}: {error!r}")
            results.append(outcome)
            for r in guard_results:
                if r.outcome.value in {"pass", "fail", "unverified"}:
                    latencies[f"{r.stage}:{r.validator}"].append(r.latency_ms)

    overall = print_report(results, latencies, args.verbose)
    return 0 if overall >= args.min_pass_rate else 1


if __name__ == "__main__":
    sys.exit(main())
