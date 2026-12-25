import os
import socket
import tomllib
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import httpx
import pytest


@pytest.fixture(scope="session")
def live_checkpoints(tmp_path_factory: pytest.TempPathFactory):
    if os.getenv("CODE_MENTOR_RUN_LIVE_TESTS") != "1":
        pytest.skip("Set CODE_MENTOR_RUN_LIVE_TESTS=1 to run live HTTP tests")

    from dotenv import dotenv_values

    config_path = Path(__file__).with_name("llm.toml")
    env_file = config_path.parents[2] / ".env"
    settings = {**dotenv_values(env_file), **os.environ}

    database_dir = tmp_path_factory.mktemp("live-http")
    checkpoints = database_dir / "checkpoints.sqlite"
    with pytest.MonkeyPatch.context() as env:
        for name, value in settings.items():
            if name.startswith("CODE_MENTOR_MCP_") and value:
                env.setenv(name, value)
        if model := settings.get("CODE_MENTOR_OPENCODE_MODEL"):
            env.setenv("CODE_MENTOR_OPENCODE_MODEL", model)
        else:
            with config_path.open("rb") as config_file:
                llm = tomllib.load(config_file)["llm"]
            key = settings.get("OPENAI_API_KEY") or settings.get("OPENAPI_API_KEY")
            if not key:
                pytest.fail("Set OPENAI_API_KEY or CODE_MENTOR_OPENCODE_MODEL in the environment or .env")
            env.setenv("OPENAI_API_KEY", key)
            env.setenv("OPENAI_API_BASE", llm["base_url"])
            env.setenv("OPENAI_MODEL", llm["model"])
            env.setenv("OPENAI_JUDGE_MODEL", llm.get("judge_model", llm["model"]))
            env.setenv("OPENAI_MAX_TOKENS", str(llm["max_tokens"]))
        env.setenv("CODE_MENTOR_MODE", "real")
        env.setenv("CODE_MENTOR_DOCKER", "0")
        env.setenv("CODE_MENTOR_PROFILE_DB", str(database_dir / "profiles.sqlite"))
        env.setenv("CODE_MENTOR_CHECKPOINT_DB", str(checkpoints))
        yield checkpoints


@pytest.fixture(scope="session")
def live_api(live_checkpoints):
    import uvicorn

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
        server = uvicorn.Server(
            uvicorn.Config(
                "code_mentor.api:app", log_level="warning", timeout_graceful_shutdown=5
            )
        )
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = monotonic() + 15
            while not server.started and worker.is_alive() and monotonic() < deadline:
                sleep(0.05)
            assert server.started, "Code Mentor did not start; see Uvicorn logs"
            with httpx.Client(
                base_url=f"http://{host}:{port}", timeout=90, trust_env=False
            ) as client:
                yield client
        finally:
            server.should_exit = True
            worker.join(timeout=10)
            assert not worker.is_alive(), "Code Mentor did not stop"
