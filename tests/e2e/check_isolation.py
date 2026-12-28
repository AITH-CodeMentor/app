"""Check the fully merged mock runtime, without giving a test container Docker access."""
import json
import sys


def check(config):
    assert config["networks"]["default"]["internal"] is True
    assert set(config["services"]) == {"api", "tests", "browser"}
    for service in config["services"].values():
        assert set(service["networks"]) == {"default"}
        assert service["read_only"] and not service.get("privileged")
        assert not any(service.get(key) for key in ("ports", "volumes", "secrets", "env_file", "network_mode"))
        assert service["cap_drop"] == ["ALL"]
        env = service["environment"]
        assert not any(key.startswith(("OPENAI_", "LANGCHAIN_", "LANGSMITH_")) for key in env)
        assert not any(value for key, value in env.items() if key.startswith("MLFLOW_"))
    for name in ("api", "tests"):
        env = config["services"][name]["environment"]
        assert env["CODE_MENTOR_MODE"] == "mock"
        assert env["CODE_MENTOR_TRACING"] == env["CODE_MENTOR_DOCKER"] == "0"
        assert env.get("CODE_MENTOR_RUN_LIVE_TESTS", "0") == "0"
    api = config["services"]["api"]
    assert "/tmp" in api["tmpfs"]
    assert api["environment"]["CODE_MENTOR_CHECKPOINT_DB"].startswith("/tmp/")
    assert api["environment"]["CODE_MENTOR_PROFILE_DB"].startswith("/tmp/")


if __name__ == "__main__":
    check(json.load(sys.stdin))
    print("Mock Compose isolation checks passed")
