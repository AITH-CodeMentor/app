import sqlite3
from pathlib import Path
from unittest.mock import Mock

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
        assert landing.headers["cache-control"] == "no-cache"
        for asset in ("app.js", "style.css"):
            assert f'./assets/{asset}?' in landing.text
        assert client.get("/assets/computer.png").status_code == 200
        for asset in ("app.js", "style.css", "workflow.js"):
            response = client.get(f"/assets/{asset}")
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-cache"
            revalidated = client.get(
                f"/assets/{asset}", headers={"If-None-Match": response.headers["etag"]}
            )
            assert revalidated.status_code == 304
            assert revalidated.headers["cache-control"] == "no-cache"
        assert client.get("/openapi.json").status_code == 200


def test_adapter_errors_are_private_and_user_errors_stay_actionable(monkeypatch, caplog):
    def fail(_):
        raise ValueError("PRIVATE_PROVIDER_PAYLOAD")

    with TestClient(app) as client:
        case = {"mode": "own", "session_id": "chat", "student_id": "me", "problem": "Вывести 1", "code": "print(2)"}
        monkeypatch.setattr(app.state.mentor.tutor.llm, "hint", fail)
        failed = client.post("/sessions", json=case)
        assert failed.status_code == 400
        assert "PRIVATE_PROVIDER_PAYLOAD" not in failed.text + caplog.text
        invalid = client.post("/sessions", json={**case, "session_id": ""})
        assert invalid.status_code == 400 and "session_id" in invalid.json()["detail"]


def test_secret_file_is_explicit_and_never_falls_back_to_another_key(tmp_path, monkeypatch):
    from code_mentor import service

    model = Mock()
    monkeypatch.setattr(service, "OpenAIMentor", model)
    monkeypatch.setenv("CODE_MENTOR_AUTH", "api")
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    key = tmp_path / "key"
    monkeypatch.setenv("OPENAI_API_KEY_FILE", str(key))
    key.write_text("test-only\n")
    key.chmod(0o644)
    with pytest.raises(RuntimeError, match="private file"):
        service.real_mentor()
    key.chmod(0o600)
    service.real_mentor()
    assert model.call_args.kwargs["api_key"] == "test-only"
    key.write_text("")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        service.real_mentor()
    model.assert_called_once()


def test_container_diagnostics_stay_out_of_public_audit_and_profile(monkeypatch):
    from code_mentor.sandbox import DisabledSandbox

    def fail(*args):
        return {"status": "container_error", "error": "PRIVATE_DAEMON_PATH"}

    monkeypatch.setattr(DisabledSandbox, "run", fail)
    with TestClient(app) as client:
        response = client.post("/sessions", json={
            "mode": "own", "session_id": "chat", "student_id": "me",
            "problem": "Вывести 1", "code": "# RUN_ME\nprint(1)",
        })
        assert response.json()["final_status"] == "error_exit"
        assert response.json()["audit_reason"]
        profile = client.get("/students/me/profile")
        assert profile.json()["events"][-1]["type"] == "container_error"
        assert "PRIVATE_DAEMON_PATH" not in response.text + profile.text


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


def test_delete_chat_removes_checkpoints_and_evidence_for_only_that_session(tmp_path: Path) -> None:
    delete_url = "/sessions/remove-me"
    resume_url = f"{delete_url}/resume"
    start = {
        "session_id": "remove-me",
        "student_id": "student",
        "mode": "own",
        "problem": "Вывести 1",
        "code": "print(0)",
    }

    with TestClient(app) as client:
        for session_id in ("remove-me", "keep-me"):
            started = client.post("/sessions", json={**start, "session_id": session_id})
            assert started.status_code == 200, started.text
            dialogue = client.post(
                f"/sessions/{session_id}/resume",
                json={"answer": {"action": "finish", "want_chat": True}},
            )
            assert dialogue.json()["waiting_for"][0]["value"]["type"] == "knowledge_dialogue"
            reply = client.post(
                f"/sessions/{session_id}/resume",
                json={"answer": {"action": "message", "text": f"Что повторить? {session_id}"}},
            )
            assert reply.status_code == 200, reply.text

        assert client.delete(delete_url, params={"student_id": "other"}).status_code == 404
        assert client.post("/sessions", json={**start, "student_id": "other"}).status_code == 400
        previous = client.get("/students/student/profile").json()
        assert {event["session_id"] for event in previous["events"]} == {"remove-me", "keep-me"}
        assert len(previous["recent_chat"]) == 2
        assert client.delete(delete_url, params={"student_id": "student"}).status_code == 204
        assert client.delete(delete_url, params={"student_id": "student"}).status_code == 204

    with TestClient(app) as restarted:
        answer = {"answer": {"action": "done"}}
        assert restarted.post(resume_url, json=answer).status_code == 400
        assert restarted.post("/sessions/keep-me/resume", json=answer).status_code == 200
        profile = restarted.get("/students/student/profile").json()
        assert {event["session_id"] for event in profile["events"]} == {"keep-me"}
        assert [turn["question"] for turn in profile["recent_chat"]] == ["Что повторить? keep-me"]

    with sqlite3.connect(tmp_path / "checkpoints.sqlite") as db:
        assert db.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall() == [("keep-me",)]
        assert db.execute("SELECT DISTINCT thread_id FROM writes").fetchall() == [("keep-me",)]
