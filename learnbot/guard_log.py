"""JSON-lines log of guard results. Only redacted text is ever written.

One line per request:
{"ts": ..., "request_id": ..., "endpoint": "chat", "session": "<sha256 prefix>",
 "mode": "explain", "passed": true, "attempts": 1, "total_ms": 812.4,
 "redacted_message": "my number is <PHONE_NUMBER> ...",
 "results": [{"validator": "detect_pii", "stage": "input", "outcome": "fail",
              "action": "redacted", "latency_ms": 31.2, "attempt": 0, "detail": "..."}]}
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from learnbot.schemas import GuardReport

MAX_LOGGED_TEXT = 500


class GuardLog:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        *,
        endpoint: str,
        session_id: str,
        report: GuardReport,
        total_ms: float,
        redacted_text: str | None,
        mode: str | None = None,
    ) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "request_id": uuid.uuid4().hex,
            "endpoint": endpoint,
            "session": _pseudonymise(session_id),
            "mode": mode,
            "passed": report.passed,
            "attempts": report.attempts,
            "total_ms": round(total_ms, 1),
            # Redacted by the input guard; None when blocked before redaction ran.
            "redacted_message": redacted_text[:MAX_LOGGED_TEXT] if redacted_text else None,
            "results": [result.model_dump(mode="json") for result in report.results],
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, self._path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _pseudonymise(session_id: str) -> str:
    """Session ids come from the client, so never log them as typed."""
    return hashlib.sha256(session_id.encode()).hexdigest()[:16]
