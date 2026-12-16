"""DistinctOptions: multiple-choice options must differ after trimming and ignoring case.

JSON Schema ``uniqueItems`` already rejects exact duplicates; this catches "Paris" and
"paris " too. Attach it to a list-of-strings field.
"""

from __future__ import annotations

from typing import Any, Callable

from guardrails.validator_base import (
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)


def duplicate_options(options: list[Any]) -> list[str]:
    seen: dict[str, str] = {}
    duplicates = []
    for option in options:
        key = " ".join(str(option).split()).casefold()
        if not key or key in seen:
            duplicates.append(str(option))
        seen.setdefault(key, str(option))
    return duplicates


@register_validator(name="learnbot/distinct_options", data_type="list")
class DistinctOptions(Validator):
    """Fails when a list holds blank or near-duplicate strings.

    **Key Properties**

    | Property                      | Description                   |
    | ----------------------------- | ----------------------------- |
    | Name for `format` attribute   | `learnbot/distinct_options`   |
    | Supported data types          | `list`                        |
    | Programmatic fix              | None (use reask)              |
    """

    def __init__(self, on_fail: Callable[..., Any] | str | None = None, **kwargs: Any) -> None:
        super().__init__(on_fail=on_fail, **kwargs)

    def _validate(self, value: Any, metadata: dict[str, Any]) -> ValidationResult:
        if not isinstance(value, list):
            return FailResult(error_message="Options must be a list.")
        duplicates = duplicate_options(value)
        if duplicates:
            return FailResult(
                error_message=f"Options must all be different and non-empty; repeated: {duplicates}."
            )
        return PassResult()
