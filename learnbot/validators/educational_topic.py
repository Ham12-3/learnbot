"""EducationalTopic: a reply must be about learning.

Two stages, cheapest first:

1. **Keyword fast path** (microseconds): a reply that uses several clearly educational
   words ("equation", "photosynthesis", "verb", "loop", "century" ...) passes at once.
2. **Zero-shot model** (about 0.4 s on CPU, local): the reply is classified against one
   learning label and several off-topic labels. It fails only when an off-topic label
   wins with a score at or above ``threshold``.

Why not ``guardrails/restrict_to_topic``? It fails unless the *learning* label itself
scores above the threshold. In our calibration with facebook/bart-large-mnli, good
history and coding replies scored 0.25-0.32 on that label, while every off-topic text
had an off-topic label win at 0.58 or more, so failing on the off-topic label is the
reliable rule.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from guardrails.validator_base import (
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)

Classifier = Callable[[str, list[str]], dict[str, Any]]
"""Same shape as a transformers zero-shot pipeline: returns {"labels": [...], "scores": [...]}."""

DEFAULT_MODEL = "facebook/bart-large-mnli"
LEARNING_LABEL = "a school subject or studying"
OFF_TOPIC_LABELS = (
    "celebrity gossip",
    "romance and dating",
    "buying products",
    "gambling",
    "cooking recipes",
)
FAST_PATH_MIN_TERMS = 3

_EDUCATION_TERMS = frozenset(
    """
    learn learning study studying revise revision exam exams test quiz homework lesson
    lessons school class teacher tutor student subject topic explain explanation example
    examples practice exercise question questions answer concept definition means meaning
    maths math mathematics algebra geometry arithmetic calculus statistics probability
    equation equations fraction fractions decimal decimals percentage percent ratio number
    numbers multiply multiplication divide division add addition subtract subtraction sum
    product factor factors prime integer variable formula graph angle angles triangle
    circle area volume perimeter solve solving simplify expand denominator numerator
    science biology chemistry physics cell cells atom atoms molecule molecules energy
    force forces gravity mass velocity acceleration photosynthesis plant plants organism
    evolution gene genes dna reaction reactions element elements compound electron
    electricity circuit wave waves light heat temperature experiment hypothesis
    history historical century centuries war battle empire king queen revolution ancient
    medieval civilisation civilization government parliament treaty dynasty
    geography climate continent river mountain population map
    language languages grammar verb verbs noun nouns adjective adverb sentence sentences
    vocabulary tense pronunciation spelling translate translation conjugate essay
    paragraph poem poetry novel author literature reading writing
    code coding program programming python javascript function functions variable loop
    loops list lists array algorithm data debug syntax compile string boolean
    memory notes flashcards revise schedule
    """.split()
)


def education_terms(text: str) -> set[str]:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return words & _EDUCATION_TERMS


def classify(text: str, classifier: Classifier, threshold: float) -> tuple[bool, str, float]:
    """(on_topic, winning_label, score)."""
    labels = [LEARNING_LABEL, *OFF_TOPIC_LABELS]
    result = classifier(text, labels)
    label, score = result["labels"][0], float(result["scores"][0])
    off_topic = label != LEARNING_LABEL and score >= threshold
    return not off_topic, label, score


def load_zero_shot(model: str = DEFAULT_MODEL, device: int | str = -1) -> Classifier:
    from transformers import pipeline

    zero_shot = pipeline("zero-shot-classification", model=model, device=device)

    def run(text: str, labels: list[str]) -> dict[str, Any]:
        return zero_shot(text[:2000], labels)

    return run


@register_validator(name="learnbot/educational_topic", data_type="string")
class EducationalTopic(Validator):
    """Fails when a reply is about something other than learning.

    **Key Properties**

    | Property                      | Description                    |
    | ----------------------------- | ------------------------------ |
    | Name for `format` attribute   | `learnbot/educational_topic`   |
    | Supported data types          | `string`                       |
    | Programmatic fix              | None (use reask)               |

    Args:
        threshold: an off-topic label must win with at least this score to fail.
        classifier: optional zero-shot callable; loaded lazily from ``model`` if omitted.
        model: Hugging Face zero-shot model name. Runs locally.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        classifier: Classifier | None = None,
        model: str = DEFAULT_MODEL,
        on_fail: Callable[..., Any] | str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(on_fail=on_fail, threshold=threshold, model=model, **kwargs)
        self._threshold = threshold
        self._model_name = model
        self._classifier = classifier

    def warm_up(self) -> None:
        """Load the model now instead of on the first off-topic-looking reply."""
        if self._classifier is None:
            self._classifier = load_zero_shot(self._model_name)

    def _validate(self, value: Any, metadata: dict[str, Any]) -> ValidationResult:
        if not isinstance(value, str):
            return FailResult(error_message="EducationalTopic expects a string.")
        terms = education_terms(value)
        if len(terms) >= FAST_PATH_MIN_TERMS:
            return PassResult(metadata={"detail": "Keyword fast path (no model call)"})
        self.warm_up()
        assert self._classifier is not None
        on_topic, label, score = classify(value, self._classifier, self._threshold)
        if on_topic:
            return PassResult(metadata={"detail": f"Model: on topic ({label} {score:.2f})"})
        return FailResult(
            error_message=(
                f"The reply is about {label}, not learning. Do not help with that: in one "
                "or two friendly sentences say you are a study tutor and suggest a related "
                "learning topic."
            ),
            metadata={"label": label, "score": round(score, 3)},
        )
