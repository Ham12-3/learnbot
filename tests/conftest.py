import os
import sys
from pathlib import Path

# Never pick up a developer's real .env or API key in tests.
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.pop("TUTOR_MODEL", None)
sys.path.insert(0, str(Path(__file__).parent))

import learnbot  # noqa: E402,F401  (switches Guardrails telemetry off before anything else)
