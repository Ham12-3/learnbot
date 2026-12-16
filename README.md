# learnbot

An AI study tutor for any subject. Learners chat with a Claude-powered tutor that explains topics, guides them through homework without giving the answer away, and writes multiple-choice quizzes.

Every user message and every model reply passes through [Guardrails AI](https://github.com/guardrails-ai/guardrails) validators before it reaches the model or the learner. All validators run locally; nothing is sent to a hosted inference service.

## Run it

You need [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 for you.

```bash
uv sync
```

```bash
cp .env.example .env
```

Set `TUTOR_MODEL` in `.env` (the default in the example is `claude-opus-5-5`). For credentials, run `ant auth login` (browser sign-in, no key to create) or set `ANTHROPIC_API_KEY` in `.env`.

```bash
uv run uvicorn learnbot.api:app --port 8000
```

Open http://localhost:8000. The first start downloads the local guard models (about 3 GB) into the Hugging Face cache. After that, startup takes about 15 seconds while the models load and warm up.

Without `TUTOR_MODEL`, the app still starts, but `/chat` and `/quiz` return 503.

### Tests and evals

```bash
uv run pytest
```

```bash
uv run python tests/evals/run_evals.py -v
```

`pytest` uses fast stub validators for the ML models, so it runs in seconds with no downloads. The eval script loads the real local models and prints a pass rate for each validator. Both use scripted model replies, so they need no API key and give the same result every run.

## API

| Endpoint | What it does |
|---|---|
| `GET /` | The chat UI: mode switch, "Quiz me" button, and an expandable guard report under every reply |
| `POST /chat` | `{session_id, message, history?, mode: "explain" \| "homework_help"}` → `{reply, redacted_message, guard_report}` |
| `POST /quiz` | `{topic, difficulty: "easy" \| "medium" \| "hard", num_questions: 1-10}` → `{quiz, guard_report}` |
| `GET /health` | Liveness check |

`guard_report` lists every check that ran, with `validator`, `stage` (input, output or schema), `outcome` (pass, fail, unverified or skipped), `action` (none, redacted, blocked, reask, fallback, truncated or exception), `detail`, `latency_ms` and `attempt`.

The client keeps the conversation history. The UI sends back `redacted_message`, not the raw text, so PII never re-enters the history. The server also redacts history again on every request.

Status codes:

| Code | When |
|---|---|
| 400 | A quiz topic failed the input guard |
| 422 | Request validation failed, or a quiz failed a content check |
| 502 | The quiz still didn't match the schema after re-asks |
| 503 | No tutor model is configured, or the model is unreachable |

## How the guards work

### Input guard

Runs on the learner's message, cheapest check first. Blocking checks stop the request before any model call.

| Order | Validator | Package | On fail |
|---|---|---|---|
| 1 | `injection_phrases`: regexes for "ignore previous instructions", "reveal your system prompt", DAN-style personas and fake `system:` turns | custom | block with a polite reply; skip the rest |
| 2 | `detect_pii`: emails, phone numbers, card numbers, IBANs, IPs, SSNs | `guardrails-ai-detect-pii` (Presidio) | **fix**: replace with `<PHONE_NUMBER>` and similar |
| 3 | `personal_details`: the learner's own name, a teacher's name, home address, postcode | custom (Presidio NER and cue phrases) | **fix**: replace with `<PERSON>` or `<ADDRESS>` |
| 4 | `toxic_language` | `guardrails-ai-toxic-language` (detoxify) | block with a polite reply |
| 5 | `detect_jailbreak` | `guardrails-ai-detect-jailbreak` | block with a polite reply |

Only the redacted text reaches the model, the logs and the guard report. Failure details for input checks never quote the message.

**Why two PII validators?** Presidio's default PII set includes `PERSON`, `LOCATION` and `DATE_TIME`. That would redact "Isaac Newton", "London" and "1066" from ordinary history and science questions. So `detect_pii` covers contact details only. `personal_details` redacts a name or place only when the learner discloses it about themselves: "my name is…", "I'm…", "my teacher Mrs…", "I live at…", or a house number and street.

### Output guard

Runs on every model reply. The cheap rule-based checks go first. If one fails, the model checks are skipped for that attempt, because the reply will be re-asked anyway.

| Order | Validator | Package | On fail |
|---|---|---|---|
| 1 | `valid_length` (`MAX_REPLY_CHARS`) | `guardrails-ai-valid-length` | re-ask; trim at a sentence end if re-asks run out |
| 2 | `hint_not_answer` (homework_help only) | custom | re-ask with a correction |
| 3 | `maths_check` | custom (SymPy) | re-ask with the right value; `unverified` if it can't parse |
| 4 | `toxic_language` | `guardrails-ai-toxic-language` | re-ask |
| 5 | `educational_topic` | custom (zero-shot NLI) | re-ask; then a redirect to learning |

**Re-ask loop.** When a check fails, the tutor gets the failure messages as a correction, for example "'7 * 8 = 54' is wrong: the left side is 56", and tries again. After `MAX_REASKS` (2) failed re-asks, the learner gets a canned safe reply. An off-topic failure gets a redirect to learning, and a reply that is only too long is trimmed.

### Custom validators

All custom validators are in `learnbot/validators/`, one module each. They use the Guardrails `register_validator`, `Validator`, `PassResult` and `FailResult` API and have no imports from the rest of learnbot, so each could be published as its own `guardrails-ai-<name>` package.

**`maths_check`** finds worked maths in a reply and recomputes it with SymPy:

- **Arithmetic and identities:** fractions, surds, powers, percentages ("15% of 80 is 12"), LaTeX (`\frac`, `\sqrt`, `\times`), Unicode (×, ÷, √, ²) and number words. Algebraic identities such as `(x+1)^2 = x^2+2x+1` are checked symbolically.
- **Rounding:** `≈` values and "to 2 d.p." / "3 s.f." statements are checked with round-half-up, within the precision shown.
- **Equation solving:** a claimed solution such as `x = 4` is checked against the latest equation in that variable, including one from the learner's question. Each step of a worked solution must keep the same solutions as the step before it.
- **Not treated as claims:** hypotheticals ("if x = 5…", "does x = 5 work?") and code blocks.
- **Unverified, not failed:** anything with units or too large to compute is passed but marked `unverified` in the guard report.
- **Safety:** the parser accepts only digits, single-letter variables, operators, `sqrt` and `pi`. It never calls `eval`, and exponents are capped.

**`hint_not_answer`** is active in `homework_help` mode only. It fails a reply that:

- states the final answer ("the answer is", `\boxed{}`, a bolded `x = 4`),
- repeats the question's calculation with its result (`17 × 3 = 51`),
- ends its working on the solved value, or
- gives no next step or question for the learner.

It allows hypotheticals ("If x = 4, does it work?") and partial steps that end with a question. With `HINT_JUDGE_ENABLED=true`, an LLM judge is called **only** when the rules are unsure: four or more worked lines and no clear leak. If the judge errors, the reply passes, and the guard report records the error.

**`educational_topic`** is a zero-shot classifier (`facebook/bart-large-mnli`). It compares a learning label against off-topic labels: celebrity gossip, romance and dating, buying products, gambling and cooking recipes. A reply fails only when an off-topic label wins with a score of at least `TOPIC_THRESHOLD`. A keyword fast path passes replies with three or more education terms without calling the model, which takes about 0.4 s otherwise.

I chose this over `guardrails-ai-restrict-to-topic`. In calibration, that validator's rule scored on-topic history at 0.25 and Python at 0.32, so it would have rejected many good replies.

**`injection_phrases`**, **`personal_details`** and **`distinct_options`** (unique quiz options, ignoring case and spaces) are small rule-based validators.

### Quiz schema

`/quiz` uses `Guard.for_pydantic` with the `Quiz` model:

- exactly `num_questions` questions,
- exactly four distinct options each,
- `correct_option_index` from 0 to 3,
- an explanation for each question.

Guardrails re-asks natively and gives the model the schema errors. If the quiz still fails after `MAX_REASKS`, the API returns a clean 502 with a safe message. A valid quiz is then checked for toxicity and topic.

### Logging

Each request writes one JSON line to `GUARD_LOG_PATH`. The line has the endpoint, mode, a hashed session id, total latency, the **redacted** message (truncated to 500 characters), and every validator result with its outcome, action and latency. Raw user text is never logged.

## Adding a validator

1. Create `learnbot/validators/my_check.py`:

   ```python
   from typing import Any
   from guardrails.validator_base import (
       FailResult, PassResult, ValidationResult, Validator, register_validator,
   )

   @register_validator(name="learnbot/my_check", data_type="string")
   class MyCheck(Validator):
       def _validate(self, value: Any, metadata: dict[str, Any]) -> ValidationResult:
           if "bad" in value:
               return FailResult(error_message="Tell the model how to fix it.")
           return PassResult()
   ```

   For a re-ask, write `error_message` as an instruction to the model. For a fix, also pass `fix_value=`. The `metadata` argument receives `question` and `mode`.

2. Add it in `learnbot/guards/factory.py`: build it in `build_guard_steps`, wrap it in a `GuardStep(name, validator, stage, fail_action)` in `assemble_steps`, and put it in `InputSteps` or `OutputSteps`.
3. Call it from `learnbot/guards/input_guard.py` or `output_guard.py`, in cost order. Cheap checks go before model checks.
4. Add unit tests in `tests/unit/` and a few cases in `tests/evals/cases.json`, written as `"output.my_check": "fail"`.

To publish one as a package, move the module to `guardrails_ai/<name>/` in its own project, name it `guardrails-ai-<name>`, and change the registry name.

## Configuration

Every setting is in [.env.example](.env.example). The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `TUTOR_MODEL` | none (required) | The Claude model for the tutor |
| `TUTOR_EFFORT` | `medium` | Effort level, from `low` to `max` |
| `TUTOR_REFUSAL_FALLBACK` | `true` | If the model declines, retry on a fallback model server-side. Set `false` to turn this off. |
| `MAX_REASKS` | `2` | Re-asks before the safe fallback |
| `MAX_REPLY_CHARS` | `2500` | Length limit |
| `HINT_JUDGE_ENABLED` / `HINT_JUDGE_MODEL` | `false` / tutor model | Optional LLM judge for unsure homework replies |
| `JAILBREAK_THRESHOLD` | `0.81` | See the caveat below |

## Notes and known limits

- **Version pin.** `guardrails-ai` is pinned to `0.11.0`. `0.10.1` was a malicious release (GHSA-xmpw-2vmm-p4p6), and `pyproject.toml` excludes it with a uv constraint.
- **Telemetry is off.** Guardrails 0.11 sends OpenTelemetry traces to a hosted endpoint by default. `learnbot/__init__.py` turns off metrics and remote inference and sets `OTEL_SDK_DISABLED=true` before anything else loads.
- **Guardrails bug workaround.** Guardrails 0.11.0's schema generator reads `maxItem` instead of `maxItems`, and crashes on arrays with more than two required items. The quiz models set both keys.
- **The jailbreak model separates poorly.** Ordinary questions score 0.67–0.78, and clear attacks score only 0.84–0.86. The 0.81 threshold sits in a narrow gap and was chosen on the eval set. The regex `injection_phrases` check runs first and catches most known attacks. Treat the model as a backstop.
- **Hard eval cases fail on purpose.** The `hard` category in the evals was written to the ideal outcome and not tuned against. Currently missed: phone numbers spelled out in words, wrong maths written in words ("seven eights are fifty-four"), and a learner's name given without a cue ("Priya Sharma here").
- **No live model in the test suite.** Tests and evals use scripted replies. They check the guards, not the quality of the tutor's answers.
