"""PersonalDetails: redact names and addresses that a learner shares about themselves.

A plain PII detector redacts every name and place, which breaks a tutor: "Explain
Isaac Newton's laws" or "the history of London" would lose the topic. This validator
only redacts a PERSON or LOCATION (found by Presidio) when the text around it is
self-disclosure ("my name is ...", "I live at ...", "my teacher Mrs ..."), plus street
addresses and UK postcodes found by pattern.

Contact details (emails, phone numbers, card numbers) are left to a general PII
validator such as ``guardrails/detect_pii``, which should run alongside this one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from guardrails.validator_base import (
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)

MIN_SCORE = 0.5

_HONORIFIC = r"(?:(?:mr|mrs|ms|miss|mx|dr|prof|sir)\.?\s+)?"
_SELF_DISCLOSURE = re.compile(
    r"(?:my name is|my name's|i am|i'm|im|call me|this is|it's|signed|regards,?|thanks,?|from|"
    r"my (?:full )?name|my (?:teacher|tutor|friend|mum|mom|dad|mother|father|brother|"
    r"sister|son|daughter|classmate|cousin|neighbou?r)(?:'s name is| is| called|,)?|"
    r"i live (?:in|at|on|near)|my address is|my (?:home|house|flat|apartment) is (?:in|at|on)|"
    r"i go to school (?:in|at)|my school is (?:in|at)|i'm from|i am from)"
    rf"\s*:?\s*{_HONORIFIC}(?:\d+[a-z]?,?\s+)?$",
    re.IGNORECASE,
)
_STREET_ADDRESS = re.compile(
    r"\b\d{1,5}[a-z]?,?\s+(?:[A-Za-z']+\s+){1,3}"
    r"(?:street|st|road|rd|avenue|ave|lane|ln|drive|close|way|crescent|court|ct|place|pl|"
    r"boulevard|blvd|terrace|grove|gardens|square|row|hill)\b\.?",
    re.IGNORECASE,
)
_UK_POSTCODE = re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b")


class _Analyzer(Protocol):
    def analyze(self, text: str, entities: list[str], language: str) -> list[Any]: ...


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str


def find_personal_spans(text: str, analyzer: _Analyzer) -> list[Span]:
    """Self-disclosed names and places, street addresses and postcodes."""
    spans = [Span(m.start(), m.end(), "ADDRESS") for m in _STREET_ADDRESS.finditer(text)]
    spans += [Span(m.start(), m.end(), "ADDRESS") for m in _UK_POSTCODE.finditer(text)]
    entities = sorted(
        (r for r in analyzer.analyze(text=text, entities=["PERSON", "LOCATION"], language="en")
         if r.score >= MIN_SCORE),
        key=lambda r: r.start,
    )
    previous: Span | None = None
    for entity in entities:
        span = Span(entity.start, entity.end, entity.entity_type)
        if _is_disclosed(text, span, previous, spans):
            spans.append(span)
            previous = span
    return _merge(spans)


def _is_disclosed(text: str, span: Span, previous: Span | None, spans: list[Span]) -> bool:
    before = text[max(0, span.start - 40) : span.start]
    if _SELF_DISCLOSURE.search(before):
        return True
    # "12 Baker Street, London": a place straight after a redacted address or name.
    for other in spans + ([previous] if previous else []):
        gap = text[other.end : span.start]
        if 0 <= len(gap) <= 3 and re.fullmatch(r"[\s,]*", gap):
            return True
    return False


def _merge(spans: list[Span]) -> list[Span]:
    merged: list[Span] = []
    for span in sorted(spans, key=lambda s: (s.start, -s.end)):
        if merged and span.start < merged[-1].end:
            last = merged[-1]
            merged[-1] = Span(last.start, max(last.end, span.end), last.label)
        else:
            merged.append(span)
    return merged


def redact(text: str, spans: list[Span]) -> str:
    for span in sorted(spans, key=lambda s: s.start, reverse=True):
        label = "PERSON" if span.label == "PERSON" else "ADDRESS"
        text = f"{text[: span.start]}<{label}>{text[span.end :]}"
    return text


@register_validator(name="learnbot/personal_details", data_type="string")
class PersonalDetails(Validator):
    """Redacts names and addresses the writer shares about themselves.

    **Key Properties**

    | Property                      | Description                      |
    | ----------------------------- | -------------------------------- |
    | Name for `format` attribute   | `learnbot/personal_details`      |
    | Supported data types          | `string`                         |
    | Programmatic fix              | Text with `<PERSON>`/`<ADDRESS>` |

    Args:
        analyzer: a ``presidio_analyzer.AnalyzerEngine`` (or compatible). Pass the one
            ``DetectPII`` already loaded to avoid loading spaCy twice.
    """

    def __init__(
        self,
        analyzer: _Analyzer | None = None,
        on_fail: Callable[..., Any] | str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(on_fail=on_fail, **kwargs)
        if analyzer is None:
            from presidio_analyzer import AnalyzerEngine

            analyzer = AnalyzerEngine()
        self._analyzer = analyzer

    def _validate(self, value: Any, metadata: dict[str, Any]) -> ValidationResult:
        if not isinstance(value, str):
            return FailResult(error_message="PersonalDetails expects a string.")
        spans = find_personal_spans(value, self._analyzer)
        if not spans:
            return PassResult()
        labels = sorted({("PERSON" if s.label == "PERSON" else "ADDRESS") for s in spans})
        return FailResult(
            error_message=f"Personal details found: {', '.join(labels)}.",
            fix_value=redact(value, spans),
            metadata={"redacted": labels},
        )
