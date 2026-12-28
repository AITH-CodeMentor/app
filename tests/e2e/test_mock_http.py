"""Black-box checks against the separate, disposable Compose API."""
import os
from uuid import uuid4

import httpx
import pytest


@pytest.fixture
def api():
    if os.getenv("CODE_MENTOR_COMPOSE_E2E") != "1":
        pytest.skip("Run with make test-e2e")
    with httpx.Client(base_url="http://api:8000", timeout=15, trust_env=False) as client:
        yield client


def post(api, path, body):
    response = api.post(path, json=body)
    response.raise_for_status()
    assert "X-MLflow-Trace-Id" not in response.headers
    data = response.json()
    assert not {"hint_candidate", "hint_review", "profile", "lesson", "calls"} & data.keys()
    assert not data["full_solution"]
    return data


def test_chat_replay_and_cleanup(api):
    student, session = uuid4().hex, uuid4().hex
    profile = f"/students/{student}/profile"
    first = post(api, "/sessions", {
        "mode": "chat", "session_id": session, "student_id": student, "topic": "списки",
    })
    assert "Демо-задание" in first["generated_task"]
    path = f"/sessions/{session}"
    message = {"answer": {"action": "message", "attachment": "print(2)", "turn_id": "one"}}
    reviewed = post(api, path + "/resume", message)
    assert reviewed["hints_given"] == 1
    before = api.get(profile).raise_for_status().json()
    assert [event["type"] for event in before["events"]] == ["suspected_gap", "hint_received"]
    assert post(api, path + "/resume", message) == reviewed
    assert api.get(profile).json() == before
    assert api.delete(path, params={"student_id": student}).status_code == 204
    assert api.get(profile).json()["events"] == []
    assert api.post(path + "/resume", json=message).status_code == 400


@pytest.mark.parametrize("mode", ["own", "practice"])
def test_workflow_resume_and_finish(api, mode):
    session = uuid4().hex
    path = f"/sessions/{session}/resume"
    data = post(api, "/sessions", {
        "mode": mode, "session_id": session, "student_id": session, "topic": "списки",
    })
    expected = "student_case" if mode == "own" else "solve_generated_task"
    assert data["waiting_for"][0]["value"]["type"] == expected
    attempt = {"code": "print(42"}
    if mode == "own":
        attempt["problem"] = "Вывести 42."
    for level in (1, 2, 3):
        answer = attempt if level == 1 else {"action": "request_hint"}
        paused = post(api, path, {"answer": answer})
        assert paused["next_nodes"] == ["student_actions"]
        assert paused["hint"] == paused["waiting_for"][0]["value"]["hint"]
        assert paused["hints_given"] == level
    finished = post(api, path, {"answer": {"action": "finish", "want_chat": False, "want_extra": False}})
    assert finished["status"] == "ended" and finished["next_nodes"] == []
