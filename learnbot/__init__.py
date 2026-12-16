"""learnbot: an educational chatbot where every message passes through Guardrails AI."""

import os

# Guardrails ships with usage telemetry switched on, exporting OpenTelemetry spans to a
# Guardrails-run endpoint. learnbot keeps everything local except the tutor model call,
# so switch it off before guardrails is imported anywhere.
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from guardrails.settings import settings as _guardrails_settings  # noqa: E402

_guardrails_settings.rc.enable_metrics = False
_guardrails_settings.rc.use_remote_inferencing = False

__all__ = ["__version__"]
__version__ = "0.1.0"
