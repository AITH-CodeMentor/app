from __future__ import annotations

import json
import os
import socket
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from .schema import ROOT, Spec


def validation_message(exc: ValidationError):
    return "; ".join(
        f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
        for error in exc.errors(include_input=False, include_context=False)[:3]
    )[:300]


def structured(model, output, instruction, data):
    """Retry only the interrupted evaluation request, never a completed chat turn."""
    try:
        from openai import APIError, APIStatusError
    except ImportError:
        return _structured(model, output, instruction, data)

    for attempt in range(3):
        try:
            return _structured(model, output, instruction, data)
        except APIStatusError:
            raise
        except APIError:
            if attempt == 2:
                raise
            print(f"Retrying interrupted {output.__name__} response ({attempt + 1}/2)", flush=True)


def _structured(model, output, instruction, data):
    client = model.with_structured_output(output, method="json_schema")
    for attempt in range(3):
        try:
            value = client.invoke(
                [
                    ("system", instruction),
                    ("human", json.dumps(data, ensure_ascii=False)),
                ]
            )
            if value is not None:
                return value
        except ValidationError as exc:
            if attempt == 2:
                raise
            instruction += "\nОшибка проверки формата: " + validation_message(exc)
        instruction += "\nПовтори со строго допустимыми полями."
    raise ValueError(f"No {output.__name__} returned")


class Ready(Spec):
    ok: bool


def subscription(models):
    from code_mentor.chatgpt import chat_model

    clients = {}
    for role, name in models.model_dump().items():
        model = chat_model(name)
        if not structured(model, Ready, "Return ok=true.", {}).ok:
            raise RuntimeError(f"Model unavailable: {role}={name}")
        print(f"ChatGPT: {role}={name} ready", flush=True)
        clients[role] = model
    return clients


@contextmanager
def local_api():
    import uvicorn

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
        server = uvicorn.Server(
            uvicorn.Config("code_mentor.api:app", log_level="warning", timeout_graceful_shutdown=5)
        )
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = monotonic() + 15
            while not server.started and worker.is_alive() and monotonic() < deadline:
                sleep(0.05)
            if not server.started:
                raise RuntimeError("Code Mentor did not start")
            with httpx.Client(base_url=f"http://{host}:{port}", timeout=180, trust_env=False) as client:
                yield client
        finally:
            server.should_exit = True
            worker.join(timeout=10)
            if worker.is_alive():
                raise RuntimeError("Code Mentor did not stop")


@contextmanager
def live_platform(mentor):
    from dotenv import dotenv_values

    settings = {**dotenv_values(ROOT.parents[1] / ".env"), **os.environ}
    platform = {
        k: v
        for k, v in settings.items()
        if v
        and (
            k.startswith("CODE_MENTOR_MCP_")
            or k in {"CODE_MENTOR_TRACING", "MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME"}
        )
    }
    with TemporaryDirectory(prefix="mentor-eval-") as directory:
        overrides = {
            **platform,
            "CODE_MENTOR_AUTH": "chatgpt",
            "CODE_MENTOR_CHATGPT_MODEL": mentor,
            "CODE_MENTOR_MODE": "real",
            "CODE_MENTOR_DOCKER": "0",
            "CODE_MENTOR_PROFILE_DB": str(Path(directory) / "profiles.sqlite"),
            "CODE_MENTOR_CHECKPOINT_DB": str(Path(directory) / "checkpoints.sqlite"),
        }
        with patch.dict(os.environ, overrides), local_api() as client:
            yield client
