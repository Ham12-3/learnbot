"""Builds every validator once. The ML models load here, so build at startup."""

from __future__ import annotations

from dataclasses import dataclass

from guardrails import OnFailAction
from guardrails.validator_base import Validator

from learnbot.config import Settings
from learnbot.llm import TutorLLM, make_hint_judge
from learnbot.schemas import Action
from learnbot.guards.steps import GuardStep
from learnbot.validators.educational_topic import EducationalTopic
from learnbot.validators.hint_not_answer import HintNotAnswer
from learnbot.validators.injection_phrases import InjectionPhrases
from learnbot.validators.maths_check import MathsCheck
from learnbot.validators.personal_details import PersonalDetails

# Contact details are always redacted. Names and places are handled by PersonalDetails,
# which only redacts them when learners share their own (so "Isaac Newton" survives).
CONTACT_ENTITIES = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "IP_ADDRESS",
    "US_SSN",
    "UK_NHS",
]


@dataclass(frozen=True)
class InputSteps:
    injection: GuardStep
    contact_pii: GuardStep
    personal_details: GuardStep
    toxicity: GuardStep
    jailbreak: GuardStep


@dataclass(frozen=True)
class OutputSteps:
    length: GuardStep
    hint_not_answer: GuardStep
    maths: GuardStep
    toxicity: GuardStep
    educational_topic: GuardStep


@dataclass(frozen=True)
class GuardSteps:
    input: InputSteps
    output: OutputSteps


def build_guard_steps(settings: Settings, judge_tutor: TutorLLM | None = None) -> GuardSteps:
    """Load the local models and wire each validator to its on-fail action."""
    from guardrails_ai.detect_jailbreak import DetectJailbreak
    from guardrails_ai.detect_pii import DetectPII
    from guardrails_ai.toxic_language import ToxicLanguage
    from guardrails_ai.valid_length import ValidLength

    _ensure_nltk_data()
    contact_pii = DetectPII(pii_entities=CONTACT_ENTITIES, use_local=True, on_fail=OnFailAction.FIX)
    personal = PersonalDetails(analyzer=contact_pii.pii_analyzer, on_fail=OnFailAction.FIX)
    toxic_in = ToxicLanguage(
        threshold=settings.toxicity_threshold, use_local=True, on_fail=OnFailAction.REFRAIN
    )
    toxic_out = ToxicLanguage(
        threshold=settings.toxicity_threshold, use_local=True, on_fail=OnFailAction.REASK
    )
    jailbreak = DetectJailbreak(
        threshold=settings.jailbreak_threshold, use_local=True, on_fail=OnFailAction.REFRAIN
    )
    topic = EducationalTopic(threshold=settings.topic_threshold, on_fail=OnFailAction.REASK)
    topic.warm_up()
    _warm_up([toxic_in, toxic_out, jailbreak, contact_pii, personal])
    topic.validate("Warm-up text about a recipe for dinner tonight.", {})
    judge = make_hint_judge(judge_tutor) if (settings.hint_judge_enabled and judge_tutor) else None

    return assemble_steps(
        injection=InjectionPhrases(on_fail=OnFailAction.REFRAIN),
        contact_pii=contact_pii,
        personal_details=personal,
        toxicity_in=toxic_in,
        jailbreak=jailbreak,
        length=ValidLength(min=1, max=settings.max_reply_chars, on_fail=OnFailAction.REASK),
        hint=HintNotAnswer(judge=judge, use_judge=judge is not None, on_fail=OnFailAction.REASK),
        maths=MathsCheck(on_fail=OnFailAction.REASK),
        toxicity_out=toxic_out,
        topic=topic,
    )


def assemble_steps(
    *,
    injection: Validator,
    contact_pii: Validator,
    personal_details: Validator,
    toxicity_in: Validator,
    jailbreak: Validator,
    length: Validator,
    hint: Validator,
    maths: Validator,
    toxicity_out: Validator,
    topic: Validator,
) -> GuardSteps:
    """Pair validators with report names and actions. Tests use it with stub validators."""
    return GuardSteps(
        input=InputSteps(
            injection=GuardStep("injection_phrases", injection, "input", Action.BLOCKED),
            contact_pii=GuardStep("detect_pii", contact_pii, "input", Action.REDACTED),
            personal_details=GuardStep("personal_details", personal_details, "input", Action.REDACTED),
            toxicity=GuardStep("toxic_language", toxicity_in, "input", Action.BLOCKED),
            jailbreak=GuardStep("detect_jailbreak", jailbreak, "input", Action.BLOCKED),
        ),
        output=OutputSteps(
            length=GuardStep("valid_length", length, "output", Action.REASK),
            hint_not_answer=GuardStep("hint_not_answer", hint, "output", Action.REASK),
            maths=GuardStep("maths_check", maths, "output", Action.REASK),
            toxicity=GuardStep("toxic_language", toxicity_out, "output", Action.REASK),
            educational_topic=GuardStep("educational_topic", topic, "output", Action.REASK),
        ),
    )


def _warm_up(validators: list[Validator]) -> None:
    """The first inference of each model is slow (lazy init); pay that at startup."""
    for validator in validators:
        validator.validate("Warm-up: how do plants make food from sunlight?", {})


def _ensure_nltk_data() -> None:
    """pip/uv installs skip the validators' post-install step, so fetch the tokenizer here."""
    import nltk

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
