import pytest
from guardrails import Guard

from learnbot.validators.hint_not_answer import HintNotAnswer, check_hint, looks_like_problem

EQUATION = "Can you help me solve 2x + 3 = 11?"
ARITHMETIC = "What is 17 × 3?"


@pytest.mark.parametrize(
    "reply, question",
    [
        ("Subtract 3 from both sides: 2x = 8. Then divide by 2, so x = 4.", EQUATION),
        ("2x + 3 = 11\n2x = 8\nx = 4\nHope that helps!", EQUATION),
        ("The answer is x = 4.", EQUATION),
        ("Final answer: 4", EQUATION),
        ("**x = 4**", EQUATION),
        ("So the solution is x = 4. Well done!", EQUATION),
        ("$\\boxed{4}$", EQUATION),
        ("17 × 3 = 51. Great job!", ARITHMETIC),
        ("Sure! 17 x 3 = 51", ARITHMETIC),
    ],
)
def test_leaked_answers_fail(reply: str, question: str) -> None:
    assert check_hint(reply, question).decision == "leak"


@pytest.mark.parametrize(
    "reply, question",
    [
        ("Good start! What could you do to both sides to get 2x on its own?", EQUATION),
        ("Subtract 3 from both sides to get 2x = 8. What should you do next to find x?", EQUATION),
        ("If x = 4, does 2x + 3 equal 11? Use that to check your own answer.", EQUATION),
        ("Think of 17 × 3 as 10 × 3 plus 7 × 3. What is 10 × 3?", ARITHMETIC),
        ("Try splitting 17 into 10 and 7 first. What do you get?", ARITHMETIC),
    ],
)
def test_guiding_hints_pass(reply: str, question: str) -> None:
    assert check_hint(reply, question).decision == "ok"


def test_reply_without_any_prompt_to_try_fails_for_a_problem() -> None:
    verdict = check_hint("You need to isolate x by using inverse operations.", EQUATION)
    assert verdict.decision == "no_guidance"


def test_small_talk_needs_no_guidance() -> None:
    assert check_hint("You're welcome! Good luck.", "thanks!").decision == "ok"


def test_lots_of_working_without_final_value_is_unsure() -> None:
    reply = "Step 1: 3x + 2 = 14\nStep 2: 3x = 12\nStep 3: 12 = 3 × 4\nStep 4: 4 × 3 = 12\nWhat do you notice?"
    assert check_hint(reply, "Solve 3x + 2 = 14").decision in {"unsure", "leak"}


@pytest.mark.parametrize(
    "question, expected",
    [("solve 2x+3=11", True), ("what is 7*8", True), ("factorise x^2 + 5x + 6", True),
     ("thanks a lot", False), ("hello", False)],
)
def test_problem_detection(question: str, expected: bool) -> None:
    assert looks_like_problem(question) is expected


# ------------------------------------------------------------------ validator behaviour


def _validate(validator: HintNotAnswer, reply: str, mode: str = "homework_help") -> object:
    guard = Guard().use(validator)
    guard.validate(reply, metadata={"question": EQUATION, "mode": mode})
    return guard.history.last.iterations.last.validator_logs[0].validation_result


def test_inactive_outside_homework_mode() -> None:
    result = _validate(HintNotAnswer(on_fail="reask"), "The answer is x = 4.", mode="explain")
    assert result.outcome == "pass"
    assert result.metadata == {"hint_check": "inactive"}


def test_rules_failure_gives_a_correction_message() -> None:
    result = _validate(HintNotAnswer(on_fail="reask"), "The answer is x = 4.")
    assert result.outcome == "fail"
    assert "next step" in result.error_message


UNSURE_REPLY = "Line 1: 3 + 4 = 7\nLine 2: 7 + 1 = 8\nLine 3: 8 + 2 = 10\nLine 4: 10 + 1 = 11\nWhat next?"


def test_judge_is_not_called_when_rules_are_sure() -> None:
    calls: list[str] = []

    def judge(question: str, reply: str) -> bool:
        calls.append(reply)
        return True

    _validate(HintNotAnswer(judge=judge, use_judge=True, on_fail="reask"), "The answer is x = 4.")
    _validate(HintNotAnswer(judge=judge, use_judge=True, on_fail="reask"), "What would you subtract first?")
    assert calls == []


def test_judge_decides_when_rules_are_unsure() -> None:
    leaky = _validate(HintNotAnswer(judge=lambda q, r: True, use_judge=True, on_fail="reask"), UNSURE_REPLY)
    clean = _validate(HintNotAnswer(judge=lambda q, r: False, use_judge=True, on_fail="reask"), UNSURE_REPLY)
    assert leaky.outcome == "fail" and leaky.metadata["hint_check"] == "judge"
    assert clean.outcome == "pass" and clean.metadata["hint_check"] == "judge"


def test_judge_flag_off_means_no_judge_call() -> None:
    def judge(question: str, reply: str) -> bool:
        raise AssertionError("judge must not be called")

    result = _validate(HintNotAnswer(judge=judge, use_judge=False, on_fail="reask"), UNSURE_REPLY)
    assert result.outcome == "pass"


def test_failing_judge_does_not_break_the_reply() -> None:
    def judge(question: str, reply: str) -> bool:
        raise RuntimeError("model down")

    result = _validate(HintNotAnswer(judge=judge, use_judge=True, on_fail="reask"), UNSURE_REPLY)
    assert result.outcome == "pass"
    assert result.metadata["hint_check"] == "judge_error"
