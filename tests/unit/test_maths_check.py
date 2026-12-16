import pytest
from guardrails import Guard

from learnbot.validators.maths_check import MathsCheck, check_text, normalise, parse_side


def status(text: str, question: str | None = None) -> str:
    return check_text(text, question).status


# ------------------------------------------------------------------ correct maths passes


@pytest.mark.parametrize(
    "text",
    [
        "3 + 4 = 7",
        "3/4 + 1/8 = 7/8",
        "1/2 + 1/3 = 5/6",
        "2/4 = 1/2 = 0.5",
        "7 × 8 = 56",
        "12 ÷ 4 = 3",
        "10 − 3 = 7",
        "2^10 = 1024",
        "5² = 25",
        "√8 = 2√2",
        "sqrt(50) = 5sqrt(2)",
        "√(16) = 4",
        "15% of 80 is 12.",
        "20% of 50 = 10",
        "12/48 = 25%",
        "50 × 1.2 = 60",
        "π ≈ 3.14",
        "pi ≈ 3.1416",
        "1/3 ≈ 0.33",
        "2/3 ≈ 0.67",
        "sqrt(2) ≈ 1.414",
        "1/3 = 0.333...",
        "pi × 100 ≈ 300",
        "1,000 + 250 = 1,250",
        "£4.50 × 2 = £9.00",
        "0.1 + 0.2 = 0.3",
        "\\frac{1}{2} + \\frac{1}{4} = \\frac{3}{4}",
        "$\\sqrt{9} = 3$",
        "3 \\times 4 = 12",
        "six plus seven: 6 plus 7 equals 13",
        "**7 × 6 = 42**",
    ],
)
def test_correct_arithmetic_is_verified(text: str) -> None:
    assert status(text) == "verified", check_text(text).errors


# ------------------------------------------------------------------ wrong maths fails


@pytest.mark.parametrize(
    "text",
    [
        "3 + 4 = 8",
        "3/4 + 1/8 = 5/8",
        "1/2 + 1/3 = 2/5",
        "7 × 8 = 54",
        "√8 = 3√2",
        "sqrt(50) = 25",
        "15% of 80 = 14",
        "12/48 = 20%",
        "pi = 3.15",
        "2/3 ≈ 0.66",
        "sqrt(2) ≈ 1.42",
        "pi × 100 ≈ 400",
        "2^10 = 1000",
        "1,000 + 250 = 1,350",
        "\\frac{1}{2} + \\frac{1}{4} = \\frac{2}{6}",
        "5 = 2 + 2",
    ],
)
def test_wrong_arithmetic_fails(text: str) -> None:
    assert status(text) == "wrong"


@pytest.mark.parametrize(
    "text",
    [
        "7 × 8 = 54. A trick: double 7 × 4.",
        "7 × 8 = 54. I hope that helps!",
        "So 3 + 4 = 8. a is not involved.",
    ],
)
def test_sentence_after_a_wrong_statement_does_not_hide_it(text: str) -> None:
    assert status(text) == "wrong"


def test_error_message_names_the_statement_and_right_value() -> None:
    report = check_text("So 7 × 8 = 54.")
    assert report.errors == ["'7 * 8 = 54' is wrong: the left side is 56."]


def test_chained_equalities_check_each_link() -> None:
    assert status("6/8 = 3/4 = 0.75") == "verified"
    assert status("6/8 = 3/4 = 0.6") == "wrong"


# ------------------------------------------------------------------ rounding


@pytest.mark.parametrize(
    "text, expected",
    [
        ("3.14159 rounded to 2 d.p. is 3.14", "verified"),
        ("3.14159 to 2 decimal places is 3.15", "wrong"),
        ("2.675 to 2 dp = 2.68", "verified"),  # half-up, not binary float rounding
        ("1234 to 2 s.f. is 1200", "verified"),
        ("0.004567 correct to 2 significant figures is 0.0046", "verified"),
        ("0.004567 to 2 sf is 0.0045", "wrong"),
        ("2.5 rounded to 0 dp is 3", "verified"),
    ],
)
def test_rounding_statements(text: str, expected: str) -> None:
    assert status(text) == expected


def test_rounded_decimal_uses_shown_digits_as_tolerance() -> None:
    assert status("10/3 = 3.33") == "verified"  # 2 dp shown -> within 0.005
    assert status("10/3 = 3.3") == "verified"
    assert status("10/3 = 3.34") == "wrong"


# ------------------------------------------------------------------ algebra


@pytest.mark.parametrize(
    "text",
    [
        "2(x + 3) = 2x + 6",
        "(x + 1)^2 = x^2 + 2x + 1",
        "(a + b)(a - b) = a^2 - b^2",
        "x(x + 2) = x^2 + 2x",
    ],
)
def test_identities_are_verified(text: str) -> None:
    assert status(text) == "verified"


def test_worked_equation_steps_and_solution() -> None:
    assert status("2x + 3 = 11\n2x = 8\nx = 4") == "verified"


def test_wrong_step_is_caught() -> None:
    report = check_text("2x + 3 = 11\n2x = 14\nx = 7")
    assert report.status == "wrong"
    assert "changes the answer" in report.errors[0]


def test_wrong_final_solution_is_caught() -> None:
    report = check_text("Subtract 3 from both sides: 2x = 8. So x = 5.")
    assert report.status == "wrong"
    assert "x = 5" in report.errors[0]


def test_quadratic_solution_accepts_either_root() -> None:
    assert status("x^2 = 9, so x = 3") == "verified"
    assert status("x^2 = 9, so x = -3") == "verified"
    assert status("x^2 = 9, so x = 4") == "wrong"


def test_fractional_solution() -> None:
    assert status("3x = 2\nx = 2/3") == "verified"
    assert status("3x = 2\nx ≈ 0.67") == "verified"
    assert status("3x = 2\nx = 3/2") == "wrong"


def test_claim_checked_against_equation_in_question() -> None:
    assert status("Nearly! But x = 5 is not right.", "Solve 2x + 3 = 11") == "wrong"


def test_hypothetical_values_are_not_claims() -> None:
    question = "Solve 2x + 3 = 11"
    assert status("Does x = 5 work? Try it.", question) != "wrong"
    assert status("If x = 2 then 3x = 6. Let's check yours.", question) != "wrong"
    assert status("Let x = 10 for a moment.", question) != "wrong"


def test_separate_examples_are_not_treated_as_steps() -> None:
    text = "Example 1: 2x = 6, so x = 3.\nExample 2: x + 5 = 7, so x = 2."
    assert status(text) == "verified"


# ------------------------------------------------------------------ final answers


def test_stated_answer_checked_against_question_calculation() -> None:
    assert status("The answer is 51.", "What is 17 × 3?") == "verified"
    assert status("The answer is 52.", "What is 17 × 3?") == "wrong"
    assert status("The answer is 12.", "What is 15% of 80?") == "verified"


# ------------------------------------------------------------------ unverified and ignored


@pytest.mark.parametrize(
    "text",
    [
        "The speed is 10 m/s = 36 km/h",  # units
        "9^9^9 = 1",  # too large to evaluate safely
    ],
)
def test_unparseable_maths_is_unverified_not_failed(text: str) -> None:
    assert status(text) == "unverified"


@pytest.mark.parametrize(
    "text",
    [
        "Photosynthesis makes glucose.",
        "E = mc^2 links energy and mass.",
        "```python\nx = x + 1\n```\nThat adds one to x.",
        "Use `total = total + price` in your loop.",
        "In Python, use == to compare values.",
        "The meeting is at 3:30.",
    ],
)
def test_no_checkable_maths(text: str) -> None:
    assert status(text) == "no_maths"


# ------------------------------------------------------------------ safety of the parser


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('echo hacked')",
        "exec('print(1)')",
        "lambda: 1",
        "open('/etc/passwd')",
        "().__class__",
        "x" * 500,
    ],
)
def test_parser_rejects_anything_but_plain_maths(text: str) -> None:
    assert parse_side(text) is None


def test_malicious_text_in_a_reply_is_ignored() -> None:
    assert status("__import__('os').system('ls') = 1") == "no_maths"


def test_normalise_handles_unicode_and_words() -> None:
    assert normalise("3 × 4 ÷ 2 − 1") == "3 * 4 / 2 - 1"
    assert normalise("five squared") == "five ^2"
    assert normalise("√2") == "sqrt(2)"


# ------------------------------------------------------------------ Guardrails integration


def test_validator_in_a_guard_reports_status_metadata() -> None:
    guard = Guard().use(MathsCheck(on_fail="reask"))
    guard.validate("7 × 8 = 56", metadata={})
    result = guard.history.last.iterations.last.validator_logs[0].validation_result
    assert result.outcome == "pass"
    assert result.metadata["maths_status"] == "verified"


def test_validator_failure_carries_correction_message() -> None:
    guard = Guard().use(MathsCheck(on_fail="reask"))
    outcome = guard.validate("7 × 8 = 54", metadata={})
    assert outcome.validation_passed is False
    assert "Recalculate" in outcome.validation_summaries[0].failure_reason
