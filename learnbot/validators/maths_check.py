"""MathsCheck: finds worked maths in a reply and re-computes it with SymPy.

Checks, cheapest first:

1. Numeric statements such as ``3/4 + 1/8 = 7/8``, ``sqrt(8) = 2*sqrt(2)`` or
   ``15% of 80 = 12``, including ``≈`` with rounding tolerance taken from the digits shown.
2. Rounding statements such as ``3.14159 to 2 d.p. is 3.14``.
3. Algebra: identities (``2(x+3) = 2x + 6``), each step of a worked equation
   (``2x + 3 = 11`` then ``2x = 8``) and claimed solutions (``x = 4``).
4. A stated final answer ("the answer is 51") against a calculation in the learner's
   question ("what is 17 x 3?"), when the question is passed in metadata.

Anything that cannot be parsed is not failed: it is reported as ``unverified`` in the
result metadata, so the caller can flag it.

Model text is never passed to ``eval`` unchecked: every expression is normalised and
must match a strict whitelist of characters and names before SymPy parses it.

Metadata keys read: ``question`` (optional str).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Callable

import sympy
from guardrails.validator_base import (
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    rationalize,
    standard_transformations,
)

MAX_EXPRESSION_CHARS = 160
MAX_STATEMENTS = 60
MAX_EXPONENT = 200
EXACT_TOLERANCE = sympy.Rational(1, 10**9)

_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
    rationalize,
)
_ALLOWED_NAMES = {"sqrt", "pi"}
_SAFE_EXPRESSION = re.compile(r"^[0-9a-z+\-*/^().\s]+$")
_PARSER_GLOBALS: dict[str, Any] = {
    name: getattr(sympy, name)
    for name in ("Integer", "Float", "Rational", "Symbol", "Add", "Mul", "Pow", "sqrt", "pi")
}

_STEP_CUES = re.compile(
    r"(→|⇒|=>|->|\bso\b|\bthen\b|\btherefore\b|\bgives\b|\bbecomes\b|\bget\b|\bleaves\b|"
    r"\bsimplif|\bsubtract|\badd|\bdivid|\bmultipl|\bexpand|\bfactor|\brearrang|\bmeans\b)"
)
_HYPOTHETICAL_CUES = re.compile(
    r"\b(if|suppose|let|let's say|say|try|trying|assume|when|check|guess|could|"
    r"might|does|test|plug|substitut)\b[^.\n]{0,40}$"
)
_ANSWER_PHRASE = re.compile(
    r"\b(?:final answer|the answer|answer)\s*(?:is|=|:)\s*\**\s*(-?\d+(?:\.\d+)?(?:/\d+)?)"
)
_ROUNDING = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(?:rounded\s*)?(?:to|correct to)\s*(\d+)\s*"
    r"(d\.?\s?p\.?|decimal places?|s\.?\s?f\.?|significant figures?)\s*"
    r"(?:is|=|≈|gives|becomes|:)\s*(-?\d+(?:\.\d+)?)"
)
_UNIT_AFTER_NUMBER = re.compile(r"\d\s+[a-z]\b(?!\s*[+\-*/^=(])")


# ----------------------------------------------------------------------------- data


@dataclass(frozen=True)
class Relation:
    """One ``lhs = rhs`` (or ``≈``) found in the text."""

    lhs_text: str
    rhs_text: str
    approx: bool
    start: int
    end: int
    hypothetical: bool
    is_step: bool  # follows the previous relation as the next line of a working


@dataclass
class MathsReport:
    checked: int = 0
    unverifiable: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.errors:
            return "wrong"
        if self.unverifiable:
            return "unverified"
        return "verified" if self.checked else "no_maths"

    def as_metadata(self) -> dict[str, Any]:
        return {
            "maths_status": self.status,
            "checked": self.checked,
            "unverified": self.unverifiable,
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class _Equation:
    variable: sympy.Symbol
    expression: sympy.Expr  # lhs - rhs
    text: str


# ----------------------------------------------------------------------- normalising

_UNICODE = {
    "×": "*", "·": "*", "∙": "*", "⋅": "*", "÷": "/", "−": "-", "–": "-", "—": "-",
    "π": "pi", "²": "^2", "³": "^3", "½": "(1/2)", "¼": "(1/4)", "¾": "(3/4)",
    "⅓": "(1/3)", "⅔": "(2/3)", "≃": "≈", "≅": "≈", "∼": "≈",
}
_WORDS = [
    (r"\bis equal to\b", "="), (r"\bequals\b", "="), (r"\bsquared\b", "^2"),
    (r"\bcubed\b", "^3"), (r"\bdivided by\b", "/"), (r"\bmultiplied by\b", "*"),
    (r"\btimes\b", "*"), (r"\bplus\b", "+"), (r"\bminus\b", "-"),
    (r"\bthe square root of\b", "sqrt"), (r"\bsquare root of\b", "sqrt"),
]


def strip_code(text: str) -> str:
    """Remove fenced and inline code, where ``=`` means assignment, not equality."""
    text = re.sub(r"```.*?```", lambda m: " " * len(m.group(0)), text, flags=re.S)
    return re.sub(r"`[^`\n]*`", lambda m: " " * len(m.group(0)), text)


def normalise(text: str) -> str:
    """Turn the many ways people write maths into one plain-text form."""
    text = text.lower()
    text = _normalise_latex(text)
    for symbol, replacement in _UNICODE.items():
        text = text.replace(symbol, replacement)
    text = re.sub(r"√\s*\(", "sqrt(", text)
    text = re.sub(r"√\s*([0-9a-z.]+)", r"sqrt(\1)", text)
    text = re.sub(r"sqrt\s*(\d+(?:\.\d+)?|[a-z]\b)", r"sqrt(\1)", text)
    for pattern, replacement in _WORDS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"\*\*(?=[^\d(\-])|(?<=[^\d)])\*\*", " ", text)  # markdown bold, not powers
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,000 -> 1000
    text = re.sub(r"[£$€]", "", text)
    text = re.sub(r"(?<=\d)\s+x\s+(?=\d)", " * ", text)  # 3 x 4 -> 3 * 4
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*", r"(\1/100)*", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", text)
    text = re.sub(r"([\d)])\s+is\s+(?=-?[\d(])", r"\1 = ", text)
    return text


def _normalise_latex(text: str) -> str:
    text = re.sub(r"\\[()\[\]]|\$", " ", text)
    for _ in range(3):  # handles one level of nesting per pass
        text = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", text)
        text = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", text)
    replacements = {
        r"\times": "*", r"\cdot": "*", r"\div": "/", r"\pi": "pi", r"\approx": "≈",
        r"\left": "", r"\right": "", r"\,": " ", r"\;": " ",
    }
    for latex, plain in replacements.items():
        text = text.replace(latex, plain)
    return text.replace("{", "(").replace("}", ")")


# ------------------------------------------------------------------------ extracting


def _mask_prose(text: str) -> str:
    """Replace prose with '|' (same length) so only maths-looking runs are left."""

    def mask_word(match: re.Match[str]) -> str:
        word = match.group(0)
        return word if word in _ALLOWED_NAMES else "|" * len(word)

    masked = re.sub(r"[a-z]{2,}", mask_word, text)
    masked = re.sub(r"(?<!\.)\.(?![\d.])", "|", masked)  # full stops end a statement; "0.5", "0.33..." stay
    return re.sub(r"[^0-9a-z+\-*/^().=≈\s|]|\n", "|", masked)


def extract_relations(text: str) -> list[Relation]:
    """Find every ``a = b = c`` (or ``≈``) chain in normalised text."""
    masked = _mask_prose(text)
    relations: list[Relation] = []
    previous_end: int | None = None
    for match in re.finditer(r"[^|]*[=≈][^|]*", masked):
        segment = match.group(0)
        if re.search(r"==|<=|>=|!=", segment):
            continue
        start = match.start() + len(segment) - len(segment.lstrip())
        before = text[max(0, start - 60) : start]
        hypothetical = bool(_HYPOTHETICAL_CUES.search(before)) or _ends_with_question(text, match.end())
        gap = text[previous_end:start] if previous_end is not None else None
        is_step = gap is not None and (gap.strip() == "" or bool(_STEP_CUES.search(gap)))
        sides = re.split(r"([=≈])", segment)
        new = _relations_from_chain(sides, start, match.end(), hypothetical, is_step)
        relations.extend(new)
        if new:
            previous_end = match.end()
        if len(relations) >= MAX_STATEMENTS:
            break
    return relations


def _relations_from_chain(
    parts: list[str], start: int, end: int, hypothetical: bool, is_step: bool
) -> list[Relation]:
    values = [_trim(part) for part in parts[0::2]]
    operators = parts[1::2]
    relations = []
    for index, operator in enumerate(operators):
        lhs, rhs = values[index], values[index + 1]
        if lhs and rhs:
            relations.append(
                Relation(lhs, rhs, operator == "≈", start, end, hypothetical, is_step and index == 0)
            )
    return relations


def _trim(side: str) -> str:
    side = side.strip()
    side = re.sub(r"^[\s.*+/^]+|[\s.*+\-/^]+$", "", side)  # dangling operators, full stops
    if side.count("(") != side.count(")"):
        side = side.strip("()")
    return side.strip()


def _ends_with_question(text: str, index: int) -> bool:
    rest = text[index : index + 40]
    sentence_end = re.search(r"[.!?\n]", rest)
    return bool(sentence_end and sentence_end.group(0) == "?")


# --------------------------------------------------------------------------- parsing


def parse_side(text: str) -> sympy.Expr | None:
    """Parse one side of a relation, or return None if it is not safe, plain maths."""
    approx_text = re.sub(r"(\d)\.\.\.+", r"\1", text)
    if len(approx_text) > MAX_EXPRESSION_CHARS or not _SAFE_EXPRESSION.match(approx_text):
        return None
    if any(word not in _ALLOWED_NAMES for word in re.findall(r"[a-z]{2,}", approx_text)):
        return None
    if _UNIT_AFTER_NUMBER.search(approx_text):
        return None  # "5 m", "3 s": units, not variables
    # "x(x + 2)" is multiplication; SymPy would otherwise try to call the symbol x.
    approx_text = re.sub(r"(?<![a-z])([a-z])\s*\(", r"\1*(", approx_text)
    try:
        expression = parse_expr(
            approx_text, local_dict={}, global_dict=dict(_PARSER_GLOBALS),
            transformations=_TRANSFORMS, evaluate=False,
        )
    except Exception:  # SymPy raises many error types on bad input
        return None
    if not isinstance(expression, sympy.Expr) or not _small_powers(expression):
        return None
    try:
        return sympy.sympify(expression)  # now evaluate; powers are known to be small
    except Exception:
        return None


def _small_powers(expression: sympy.Expr) -> bool:
    for power in expression.atoms(sympy.Pow):
        exponent = power.exp
        if exponent.is_number and abs(sympy.N(exponent)) > MAX_EXPONENT:
            return False
        if any(isinstance(arg, sympy.Pow) for arg in power.base.atoms(sympy.Pow)) and exponent.is_number:
            if abs(sympy.N(exponent)) > 10:
                return False
    return True


def _plain_number(text: str) -> Decimal | None:
    if re.fullmatch(r"-?\d+(\.\d+)?", text.strip()):
        return Decimal(text.strip())
    return None


def tolerance_for(lhs_text: str, rhs_text: str, approx: bool) -> sympy.Rational:
    """How close two numbers must be, given the digits the reply chose to show."""
    tolerance = EXACT_TOLERANCE
    approximated = approx or "..." in lhs_text or "..." in rhs_text
    for side in (lhs_text, rhs_text):
        number = _plain_number(side.replace("...", ""))
        if number is None:
            continue
        exponent = number.normalize().as_tuple().exponent if number else 0
        assert isinstance(exponent, int)
        if "." in side:
            decimals = len(side.split(".")[1].rstrip("."))
            tolerance = max(tolerance, sympy.Rational(1, 2) * sympy.Rational(1, 10**decimals))
        elif approximated:
            tolerance = max(tolerance, sympy.Rational(1, 2) * 10 ** max(exponent, 0))
    if approximated and tolerance == EXACT_TOLERANCE:
        tolerance = sympy.Rational(1, 100)
    return tolerance


# -------------------------------------------------------------------------- checking


def check_text(text: str, question: str | None = None) -> MathsReport:
    """Run every check on a reply. Pure function, easy to unit test."""
    report = MathsReport()
    normalised = normalise(strip_code(text))
    _check_rounding_statements(normalised, report)
    state = _WorkingState(equations=_question_equations(question))
    for relation in extract_relations(normalised):
        _check_relation(relation, state, report)
    if question:
        _check_final_answer(normalised, normalise(strip_code(question)), report)
    return report


@dataclass
class _WorkingState:
    """What earlier relations established, so later ones can be checked against it."""

    equations: list[_Equation] = field(default_factory=list)
    last_equation: _Equation | None = None  # set only if the previous relation was an equation


def _question_equations(question: str | None) -> list[_Equation]:
    """Equations in the learner's question, used as references for claimed solutions."""
    if not question:
        return []
    equations = []
    for relation in extract_relations(normalise(strip_code(question))):
        lhs, rhs = parse_side(relation.lhs_text), parse_side(relation.rhs_text)
        if lhs is None or rhs is None:
            continue
        symbols = lhs.free_symbols | rhs.free_symbols
        if len(symbols) == 1 and _solution_claim(lhs, rhs, next(iter(symbols))) is None:
            text = f"{relation.lhs_text} = {relation.rhs_text}"
            equations.append(_Equation(next(iter(symbols)), sympy.expand(lhs - rhs), text))
    return equations


def _check_relation(relation: Relation, state: _WorkingState, report: MathsReport) -> None:
    lhs, rhs = parse_side(relation.lhs_text), parse_side(relation.rhs_text)
    previous_equation, state.last_equation = state.last_equation, None
    if lhs is None or rhs is None:
        if _looks_numeric(relation.lhs_text) or _looks_numeric(relation.rhs_text):
            report.unverifiable += 1
        return
    symbols = lhs.free_symbols | rhs.free_symbols
    shown = f"{relation.lhs_text} {'≈' if relation.approx else '='} {relation.rhs_text}"
    if not symbols:
        _check_numeric(lhs, rhs, relation, shown, report)
    elif len(symbols) == 1:
        _check_single_variable(
            lhs, rhs, next(iter(symbols)), relation, shown, previous_equation, state, report
        )
    elif _is_identity(lhs, rhs):
        report.checked += 1
    else:
        report.unverifiable += 1  # formulas in several variables, e.g. a^2 + b^2 = c^2


def _looks_numeric(text: str) -> bool:
    return bool(re.search(r"\d", text))


def _check_numeric(
    lhs: sympy.Expr, rhs: sympy.Expr, relation: Relation, shown: str, report: MathsReport
) -> None:
    left, right = sympy.N(lhs, 30), sympy.N(rhs, 30)
    if not (left.is_real and right.is_real):
        report.unverifiable += 1
        return
    report.checked += 1
    tolerance = tolerance_for(relation.lhs_text, relation.rhs_text, relation.approx)
    if not _close(left, right, tolerance):
        report.errors.append(f"'{shown}' is wrong: the left side is {_show(lhs)}.")


def _close(value: sympy.Expr, target: sympy.Expr, tolerance: sympy.Rational) -> bool:
    difference = abs(sympy.N(value - target, 30))
    if tolerance == EXACT_TOLERANCE:  # exact: allow only float noise, relative to size
        return bool(difference <= tolerance * max(1, abs(sympy.N(target, 30))))
    return bool(difference <= tolerance)


def _check_single_variable(
    lhs: sympy.Expr,
    rhs: sympy.Expr,
    variable: sympy.Symbol,
    relation: Relation,
    shown: str,
    previous_equation: _Equation | None,
    state: _WorkingState,
    report: MathsReport,
) -> None:
    if _is_identity(lhs, rhs):
        report.checked += 1
        return
    claim = _solution_claim(lhs, rhs, variable)
    if claim is not None:
        if not relation.hypothetical:
            _check_claim(variable, claim, relation, shown, state.equations, report)
        return
    if relation.hypothetical:
        return  # "if x = 2 then 3x = 6": an example, not part of the working
    equation = _Equation(variable, sympy.expand(lhs - rhs), shown)
    chained = previous_equation is not None and previous_equation.variable == variable
    if relation.is_step and chained:
        assert previous_equation is not None
        _check_step(previous_equation, equation, report)
    state.equations.append(equation)
    state.last_equation = equation


def _solution_claim(lhs: sympy.Expr, rhs: sympy.Expr, variable: sympy.Symbol) -> sympy.Expr | None:
    if lhs == variable and rhs.is_number:
        return rhs
    if rhs == variable and lhs.is_number:
        return lhs
    return None


def _latest_equation(equations: list[_Equation], variable: sympy.Symbol) -> _Equation | None:
    for equation in reversed(equations):
        if equation.variable == variable:
            return equation
    return None


def _check_claim(
    variable: sympy.Symbol,
    value: sympy.Expr,
    relation: Relation,
    shown: str,
    equations: list[_Equation],
    report: MathsReport,
) -> None:
    reference = _latest_equation(equations, variable)
    if reference is None:
        return  # nothing to check it against (a definition such as "let x = 3")
    solutions = _real_solutions(reference)
    if solutions is None:
        report.unverifiable += 1
        return
    report.checked += 1
    tolerance = tolerance_for(relation.lhs_text, relation.rhs_text, relation.approx)
    if not any(_close(value, solution, tolerance) for solution in solutions):
        expected = ", ".join(_show(s) for s in solutions) or "no real solution"
        report.errors.append(f"'{shown}' does not solve '{reference.text}' ({variable} = {expected}).")


def _check_step(previous: _Equation, current: _Equation, report: MathsReport) -> None:
    before, after = _real_solutions(previous), _real_solutions(current)
    if before is None or after is None:
        report.unverifiable += 1
        return
    report.checked += 1
    if not set(before) <= set(after):  # a step may add roots (squaring) but not lose them
        report.errors.append(
            f"The step from '{previous.text}' to '{current.text}' changes the answer "
            f"({previous.variable} = {', '.join(_show(s) for s in before) or 'none'} before it)."
        )


def _real_solutions(equation: _Equation) -> list[sympy.Expr] | None:
    try:
        solutions = sympy.solve(equation.expression, equation.variable)
    except Exception:
        return None
    if not isinstance(solutions, list):
        return None
    return [sympy.nsimplify(s) for s in solutions if s.is_real]


def _is_identity(lhs: sympy.Expr, rhs: sympy.Expr) -> bool:
    try:
        return sympy.simplify(lhs - rhs) == 0
    except Exception:
        return False


def _check_rounding_statements(text: str, report: MathsReport) -> None:
    for match in _ROUNDING.finditer(text):
        value, places, unit, stated = match.groups()
        report.checked += 1
        expected = _round(Decimal(value), int(places), significant=unit.startswith("s"))
        if Decimal(stated) != expected:
            report.errors.append(
                f"{value} to {places} {'s.f.' if unit.startswith('s') else 'd.p.'} "
                f"is {expected}, not {stated}."
            )


def _round(value: Decimal, places: int, significant: bool) -> Decimal:
    if significant:
        if value == 0:
            return value
        places = places - value.copy_abs().adjusted() - 1
    quantum = Decimal(1).scaleb(-places)
    return value.quantize(quantum, rounding=ROUND_HALF_UP) if places >= 0 else (
        (value / quantum).quantize(Decimal(1), rounding=ROUND_HALF_UP) * quantum
    )


def _check_final_answer(reply: str, question: str, report: MathsReport) -> None:
    expected = _question_value(question)
    if expected is None:
        return
    for match in _ANSWER_PHRASE.finditer(reply):
        stated = parse_side(match.group(1))
        if stated is None:
            continue
        report.checked += 1
        tolerance = tolerance_for(match.group(1), "", approx=False)
        if not _close(stated, expected, tolerance):
            report.errors.append(
                f"The stated answer {match.group(1)} is wrong: the question works out to {_show(expected)}."
            )


def _question_value(question: str) -> sympy.Expr | None:
    """The value of a plain calculation in the question, e.g. 'what is 17 * 3?'."""
    for segment in re.split(r"\|+", _mask_prose(question)):
        candidate = _trim(segment)
        if "=" in candidate or not re.search(r"\d\s*[+\-*/^]\s*[\d(s]|sqrt", candidate):
            continue
        value = parse_side(candidate)
        if value is not None and value.is_number:
            return value
    return None


def _show(value: sympy.Expr) -> str:
    value = sympy.nsimplify(value) if not isinstance(value, sympy.Float) else value
    if isinstance(value, sympy.Integer):
        return str(value)
    if isinstance(value, sympy.Rational):
        return f"{value} (about {float(value):.6g})"
    return f"{float(sympy.N(value)):.6g}"


# ------------------------------------------------------------------------- validator


@register_validator(name="learnbot/maths_check", data_type="string")
class MathsCheck(Validator):
    """Fails when a reply's worked maths is wrong; flags maths it cannot verify.

    **Key Properties**

    | Property                      | Description                  |
    | ----------------------------- | ---------------------------- |
    | Name for `format` attribute   | `learnbot/maths_check`       |
    | Supported data types          | `string`                     |
    | Programmatic fix              | None (use reask)             |

    Pass results carry ``metadata["maths_status"]``: ``verified``, ``unverified`` or
    ``no_maths``.
    """

    def __init__(self, on_fail: Callable[..., Any] | str | None = None, **kwargs: Any) -> None:
        super().__init__(on_fail=on_fail, **kwargs)

    def _validate(self, value: Any, metadata: dict[str, Any]) -> ValidationResult:
        if not isinstance(value, str):
            return FailResult(error_message="MathsCheck expects a string.")
        report = check_text(value, metadata.get("question"))
        if report.errors:
            return FailResult(
                error_message="Maths errors: " + " ".join(report.errors)
                + " Recalculate and correct these.",
                metadata=report.as_metadata(),
            )
        return PassResult(metadata=report.as_metadata())
