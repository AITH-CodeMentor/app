"""Optional FastAPI entrypoint: uvicorn code_mentor.api:app --reload.

Demonstration deployment: synchronous endpoints are run in FastAPI threadpool;
for multiple workers use a dedicated persistent LangGraph server/checkpointer.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from langgraph.checkpoint.sqlite import SqliteSaver

from . import tracing
from .errors import InputError, ServiceError
from .service import MentorService, make_dependencies

log = logging.getLogger(__name__)


class SessionStart(BaseModel):
    session_id: str
    student_id: str
    mode: str = ""
    topic: str = ""
    text: str | None = None
    attachment: str = ""
    problem: str = ""
    code: str = ""
    question: str = ""
    tests: list[dict[str, str]] = Field(default_factory=list)


class ResumeRequest(BaseModel):
    answer: dict[str, Any]


@asynccontextmanager
async def lifespan(app: FastAPI):
    llm, profiles, runner, tasks = make_dependencies()
    with SqliteSaver.from_conn_string(os.getenv("CODE_MENTOR_CHECKPOINT_DB", "checkpoints.sqlite3")) as saver:
        app.state.mentor = MentorService(llm, profiles, runner, saver, task_provider=tasks)
        try:
            yield
        finally:
            tracing.flush(app.state.mentor.tracer)


app = FastAPI(title="Code Mentor — exact user workflow", lifespan=lifespan)


@app.middleware("http")
async def trace_turns(request: Request, call_next):
    if request.method != "POST" or not request.app.state.mentor.tracer:
        return await call_next(request)
    with tracing.http_request(request.headers) as headers:
        response = await call_next(request)
        response.headers.update(headers)
        return response


def _session_call(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except (InputError, ServiceError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except (ValueError, RuntimeError) as exc:
        # Provider and schema errors can contain private inputs or rejected drafts.
        log.warning("Session operation failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=400, detail="Не удалось обработать запрос. Повтори сообщение.") from None


@app.post("/sessions")
def start_session(body: SessionStart, request: Request):
    return _session_call(request.app.state.mentor.start, **body.model_dump())


@app.post("/sessions/{session_id}/resume")
def resume_session(session_id: str, body: ResumeRequest, request: Request):
    return _session_call(request.app.state.mentor.resume, session_id, body.answer)


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str, request: Request, student_id: str = Query(min_length=1)):
    if not _session_call(request.app.state.mentor.delete_session, session_id, student_id):
        raise HTTPException(status_code=404, detail="Чат не найден.")
    return Response(status_code=204)


@app.get("/students/{student_id}/profile")
def get_profile(student_id: str, request: Request):
    return request.app.state.mentor.profile(student_id)


web_dir = Path(__file__).with_name("web")
app.mount("/assets", StaticFiles(directory=web_dir), name="assets")


@app.middleware("http")
async def revalidate_frontend(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in {"/", "/assets/app.js", "/assets/workflow.js", "/assets/style.css"}:
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(web_dir / "index.html", media_type="text/html")
