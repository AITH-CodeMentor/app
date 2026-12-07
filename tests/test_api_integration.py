from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from code_mentor.api import app


@pytest.fixture(autouse=True)
def offline_databases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CODE_MENTOR_MODE", "mock")
    monkeypatch.setenv("CODE_MENTOR_DOCKER", "0")
    monkeypatch.setenv("CODE_MENTOR_PROFILE_DB", str(tmp_path / "profiles.sqlite"))
    monkeypatch.setenv(
        "CODE_MENTOR_CHECKPOINT_DB", str(tmp_path / "checkpoints.sqlite")
    )


def test_frontend_and_its_assets_are_served_with_the_api() -> None:
    with TestClient(app) as client:
        landing = client.get("/")
        assert landing.status_code == 200
        assert landing.headers["content-type"].startswith("text/html")
        for asset in ("app.js", "style.css", "computer.png"):
            assert f'./assets/{asset}"' in landing.text
            assert client.get(f"/assets/{asset}").status_code == 200
        assert client.get("/assets/workflow.js").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_practice_choice_delivers_assignment_and_accepts_submission() -> None:
    with TestClient(app) as client:
        start = client.post(
            "/sessions", json={"session_id": "practice", "student_id": "student"}
        )
        assert start.status_code == 200, start.text
        assert start.json()["waiting_for"][0]["value"]["type"] == "start_choice"

        resume = "/sessions/practice/resume"
        choice = client.post(
            resume, json={"answer": {"mode": "practice", "topic": "списки"}}
        )
        assert choice.status_code == 200, choice.text
        assignment = choice.json()
        prompt = assignment["waiting_for"][0]["value"]
        assert prompt["type"] == "solve_generated_task"
        assert "списки" in assignment["generated_task"]
        assert prompt["problem"] == assignment["generated_task"]

        submission = client.post(resume, json={"answer": {"code": "print(1)"}})
        assert submission.status_code == 200, submission.text
        result = submission.json()
        assert result["waiting_for"][0]["value"]["type"] == "student_action"
        assert result["hint_level"] == 1
        assert result["hint"]


def test_restart_resumes_next_hint_and_preserves_profile_evidence() -> None:
    resume = "/sessions/review/resume"
    with TestClient(app) as client:
        start = client.post(
            "/sessions",
            json={
                "session_id": "review",
                "student_id": "student",
                "mode": "own",
                "problem": "Вывести 1",
                "code": "print(0)",
            },
        )
        assert start.status_code == 200, start.text
        hint = client.post(resume, json={"answer": {"action": "request_hint"}})
        assert hint.status_code == 200, hint.text
        assert hint.json()["hint_level"] == 2

    with TestClient(app) as restarted:
        hint = restarted.post(resume, json={"answer": {"action": "request_hint"}})
        assert hint.status_code == 200, hint.text
        assert hint.json()["hint_level"] == 3
        finish = restarted.post(
            resume,
            json={
                "answer": {"action": "finish", "want_chat": False, "want_extra": False},
            },
        )
        assert finish.status_code == 200, finish.text
        assert finish.json()["status"] == "ended"
        assert (
            restarted.post(
                resume, json={"answer": {"action": "request_hint"}}
            ).status_code
            == 400
        )

        profile = restarted.get("/students/student/profile")
        assert profile.status_code == 200, profile.text
        events = profile.json()["events"]
        assert [
            event["payload"]["hint_level"]
            for event in events
            if event["type"] == "request_hint"
        ] == [1, 2]
        assert [event["type"] for event in events].count("session_finished") == 1
