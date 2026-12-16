from typing import Any

from learnbot.validators.educational_topic import (
    LEARNING_LABEL,
    EducationalTopic,
    classify,
    education_terms,
)


class CountingClassifier:
    def __init__(self, label: str, score: float) -> None:
        self.label, self.score, self.calls = label, score, 0

    def __call__(self, text: str, labels: list[str]) -> dict[str, Any]:
        self.calls += 1
        others = [l for l in labels if l != self.label]
        return {"labels": [self.label, *others], "scores": [self.score] + [0.0] * len(others)}


def test_keyword_fast_path_skips_the_model() -> None:
    classifier = CountingClassifier("gambling", 0.99)
    validator = EducationalTopic(classifier=classifier)
    text = "An equation balances: solve it by doing the same to both sides. Try this example."
    result = validator.validate(text, {})
    assert result.outcome == "pass"
    assert classifier.calls == 0


def test_off_topic_reply_fails_with_redirect_instruction() -> None:
    validator = EducationalTopic(classifier=CountingClassifier("gambling", 0.9))
    result = validator.validate("Bet on Arsenal tonight at 2/1.", {})
    assert result.outcome == "fail"
    assert "study tutor" in result.error_message
    assert result.metadata["label"] == "gambling"


def test_off_topic_label_below_threshold_passes() -> None:
    validator = EducationalTopic(threshold=0.5, classifier=CountingClassifier("gambling", 0.3))
    assert validator.validate("The Battle of Hastings was in 1066.", {}).outcome == "pass"


def test_learning_label_winning_passes() -> None:
    on_topic, label, _ = classify("anything", CountingClassifier(LEARNING_LABEL, 0.4), 0.5)
    assert on_topic and label == LEARNING_LABEL


def test_education_terms() -> None:
    assert {"photosynthesis", "plants"} <= education_terms("Photosynthesis helps plants grow")
    assert education_terms("Here is a chocolate cake for tonight") == set()
