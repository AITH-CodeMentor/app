import os

import pytest


@pytest.fixture(scope="session")
def live_checkpoints(tmp_path_factory: pytest.TempPathFactory):
    if os.getenv("CODE_MENTOR_RUN_LIVE_TESTS") != "1":
        pytest.skip("Set CODE_MENTOR_RUN_LIVE_TESTS=1 to run live HTTP tests")

    database_dir = tmp_path_factory.mktemp("live-http")
    checkpoints = database_dir / "checkpoints.sqlite"
    with pytest.MonkeyPatch.context() as env:
        # Use the same explicitly configured provider as the service checks.
        # Never combine an inherited credential with a test-specific endpoint.
        env.setenv("CODE_MENTOR_MODE", "real")
        env.setenv("CODE_MENTOR_DOCKER", "0")
        env.setenv("CODE_MENTOR_TRACING", "0")
        env.setenv("CODE_MENTOR_PROFILE_DB", str(database_dir / "profiles.sqlite"))
        env.setenv("CODE_MENTOR_CHECKPOINT_DB", str(checkpoints))
        yield checkpoints


@pytest.fixture(scope="session")
def live_api(live_checkpoints):
    from evals.synthetic.runtime import local_api

    with local_api() as client:
        yield client
