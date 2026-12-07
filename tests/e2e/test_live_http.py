from pathlib import Path
from uuid import uuid4

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver


def json_response(response: httpx.Response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()


def resume(client: httpx.Client, session_id: str, **answer) -> dict:
    return json_response(
        client.post(f"/sessions/{session_id}/resume", json={"answer": answer})
    )


def waiting_for(response: dict, interrupt_type: str) -> dict:
    assert response["status"] == "waiting", response
    prompts = response["waiting_for"]
    assert [prompt["value"]["type"] for prompt in prompts] == [interrupt_type], response
    return prompts[0]["value"]


def assert_reviewed_hint(response: dict, level: int, checkpoints: Path) -> None:
    prompt = waiting_for(response, "student_action")
    assert (
        response["hints_given"]
        == response["hint_level"]
        == prompt["hint_level"]
        == level
    )
    assert response["hint"].strip()
    assert response["hint"] == prompt["hint"]
    assert not response["full_solution"]

    config = {"configurable": {"thread_id": response["session_id"]}}
    with SqliteSaver.from_conn_string(str(checkpoints)) as saver:
        review = saver.get(config)["channel_values"]["hint_review"]

    assert review["checks"], review
    if review["used_fallback"]:
        assert len(review["checks"]) == 2, review


def test_own_code_review_and_finish(live_api: httpx.Client, live_checkpoints: Path):
    session_id = uuid4().hex
    started = json_response(
        live_api.post(
            "/sessions",
            json={
                "session_id": session_id,
                "student_id": session_id,
            },
        )
    )
    waiting_for(started, "start_choice")

    chosen = resume(live_api, session_id, mode="own")
    waiting_for(chosen, "student_case")

    incomplete = resume(live_api, session_id, problem="Напечатать число 42.")
    assert "code" in waiting_for(incomplete, "clarification")["accepted_fields"]

    first = resume(
        live_api,
        session_id,
        code="print(42",
        question="Почему Python сообщает SyntaxError?",
    )
    assert_reviewed_hint(first, 1, live_checkpoints)
    assert first["knowledge_hypothesis"]["technical_cause"].strip()

    second = resume(live_api, session_id, action="request_hint")
    assert_reviewed_hint(second, 2, live_checkpoints)

    finished = resume(
        live_api, session_id, action="finish", want_chat=False, want_extra=False
    )
    assert finished["status"] == "ended"
    assert finished["final_status"] == "finished"
    assert finished["waiting_for"] == []

    profile = json_response(live_api.get(f"/students/{session_id}/profile"))
    assert [event["type"] for event in profile["events"]].count("session_finished") == 1
    hint_requests = [
        event for event in profile["events"] if event["type"] == "request_hint"
    ]
    assert [event["payload"]["hint_level"] for event in hint_requests] == [1]


def test_knowledge_dialogue_persists_in_profile(
    live_api: httpx.Client, live_checkpoints: Path
):
    session_id = uuid4().hex
    started = json_response(
        live_api.post(
            "/sessions",
            json={
                "session_id": session_id,
                "student_id": session_id,
                "mode": "own",
                "problem": "Напечатать числа от 1 до 3.",
                "code": "for i in range(1, 4)\n    print(i)",
                "question": "Почему Python сообщает SyntaxError в первой строке?",
            },
        )
    )
    assert_reviewed_hint(started, 1, live_checkpoints)

    dialogue = resume(
        live_api, session_id, action="finish", want_chat=True, want_extra=False
    )
    waiting_for(dialogue, "knowledge_dialogue")

    question = "Как Python понимает, где начинается тело цикла?"
    turn = resume(live_api, session_id, action="message", text=question)
    prompt = waiting_for(turn, "knowledge_dialogue")
    assert len(prompt["history"]) == 1
    reply = prompt["history"][0]
    assert reply["question"] == question
    assert reply["answer"].strip()

    finished = resume(live_api, session_id, action="done")
    assert finished["status"] == "ended"
    assert finished["dialogue_history"] == [reply]

    profile = json_response(live_api.get(f"/students/{session_id}/profile"))
    assert [(item["question"], item["answer"]) for item in profile["recent_chat"]] == [
        (question, reply["answer"])
    ]
