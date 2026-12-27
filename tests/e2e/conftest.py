import os
import tomllib
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def live_checkpoints(tmp_path_factory: pytest.TempPathFactory):
    if os.getenv("CODE_MENTOR_RUN_LIVE_TESTS") != "1":
        pytest.skip("Set CODE_MENTOR_RUN_LIVE_TESTS=1 to run live HTTP tests")

    from dotenv import dotenv_values
    from code_mentor.service import auth_mode

    config_path = Path(__file__).with_name("llm.toml")
    env_file = config_path.parents[2] / ".env"
    settings = {**dotenv_values(env_file), **os.environ}

    database_dir = tmp_path_factory.mktemp("live-http")
    checkpoints = database_dir / "checkpoints.sqlite"
    with pytest.MonkeyPatch.context() as env:
        for name, value in settings.items():
            if name.startswith("CODE_MENTOR_MCP_") and value:
                env.setenv(name, value)
        env.setenv("CODE_MENTOR_AUTH", auth_mode(settings))
        if auth_mode(settings) == "chatgpt":
            if settings.get("CODE_MENTOR_CHATGPT_MODEL"):
                env.setenv("CODE_MENTOR_CHATGPT_MODEL", settings["CODE_MENTOR_CHATGPT_MODEL"])
        else:
            with config_path.open("rb") as config_file:
                llm = tomllib.load(config_file)["llm"]
            key = settings.get("OPENAI_API_KEY") or settings.get("OPENAPI_API_KEY")
            if not key:
                pytest.fail("Set OPENAI_API_KEY or choose CODE_MENTOR_AUTH=chatgpt")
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
    from evals.synthetic.runtime import local_api

    with local_api() as client:
        yield client
