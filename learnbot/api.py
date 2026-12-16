"""HTTP API and the chat UI."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from learnbot.config import Settings, get_settings
from learnbot.guard_log import GuardLog
from learnbot.llm import AnthropicTutor, TutorError, TutorLLM
from learnbot.quiz import QuizContentError, QuizSchemaError
from learnbot.schemas import ChatRequest, ChatResponse, QuizRequest, QuizResponse
from learnbot.service import QuizInputRejected, TutorService, TutorUnavailable

STATIC_DIR = Path(__file__).parent / "static"
logger = logging.getLogger("learnbot")


def build_service() -> TutorService:
    """Load settings, the tutor client and every validator (this loads the ML models)."""
    from learnbot.guards.factory import build_guard_steps

    settings = get_settings()
    tutor: TutorLLM | None
    try:
        tutor = AnthropicTutor(settings)
    except TutorError as error:
        logger.warning("Tutor model unavailable: %s", error)
        tutor = None
    steps = build_guard_steps(settings, judge_tutor=_judge_tutor(settings, tutor))
    return TutorService(settings, tutor, steps, GuardLog(settings.guard_log_path))


def _judge_tutor(settings: Settings, tutor: TutorLLM | None) -> TutorLLM | None:
    """The hint judge uses HINT_JUDGE_MODEL if set (a cheaper model is fine), else the tutor."""
    if not settings.hint_judge_enabled or tutor is None or not settings.hint_judge_model:
        return tutor
    judge_settings = settings.model_copy(update={"tutor_model": settings.hint_judge_model, "tutor_max_tokens": 1024})
    return AnthropicTutor(judge_settings)


def create_app(service: TutorService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or build_service()
        yield

    app = FastAPI(title="learnbot", version="0.1.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # Plain `def` handlers: validators and the model call are blocking, so FastAPI runs
    # them in its thread pool instead of blocking the event loop.
    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, request: Request) -> ChatResponse:
        return _service(request).chat(body)

    @app.post("/quiz", response_model=QuizResponse)
    def quiz(body: QuizRequest, request: Request) -> QuizResponse:
        return _service(request).quiz(body)

    _add_error_handlers(app)
    return app


def _service(request: Request) -> TutorService:
    return request.app.state.service  # type: ignore[no-any-return]


def _add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(QuizSchemaError)
    def quiz_schema_failed(_: Request, __: QuizSchemaError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"detail": "Sorry, we couldn't build a valid quiz right now. Please try again."},
        )

    @app.exception_handler(QuizContentError)
    def quiz_content_failed(_: Request, __: QuizContentError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": "Quizzes are for learning topics. Try a school subject or skill."},
        )

    @app.exception_handler(QuizInputRejected)
    def quiz_input_rejected(_: Request, error: QuizInputRejected) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"detail": error.reply, "guard_report": error.report.model_dump(mode="json")},
        )

    @app.exception_handler(TutorUnavailable)
    def tutor_unavailable(_: Request, error: TutorUnavailable) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(error)})


app = create_app()
