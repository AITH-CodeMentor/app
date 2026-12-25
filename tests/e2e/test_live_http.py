import os
import re
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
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


def test_p1_missing_rule_feedback_and_new_attempt(
    live_api: httpx.Client, live_checkpoints: Path
):
    session = uuid4().hex
    first = json_response(
        live_api.post(
            "/sessions",
            json={
                "session_id": session,
                "student_id": session,
                "mode": "own",
                "problem": "Дан возраст в годах. Вывести YES, если вход разрешён по возрасту, иначе NO.",
                "code": 'age = int(input())\nprint("YES" if age > 18 else "NO")',
            },
        )
    )
    question = waiting_for(first, "clarification")["message"]
    assert re.search(r"возраст|лет|18", question, re.I), question
    assert not first["hints_given"] and not first["full_solution"]
    reviewed = resume(
        live_api, session, action="message", text="Вход разрешён с 18 лет включительно."
    )
    assert_reviewed_hint(reviewed, 1, live_checkpoints)
    assert "18" in str(reviewed["knowledge_hypothesis"])
    assert not re.search(r">=|≥|age\s*>|print\(", reviewed["hint"]), reviewed["hint"]
    definition = resume(
        live_api, session, action="message", text="А что такое O(log n)?"
    )
    reply = waiting_for(definition, "tutoring_reply")
    assert reply["stage"] == "student_action"
    assert "логарифм" in reply["message"].lower() and "16" in reply["message"]
    assert definition["hints_given"] == 1 and not definition["full_solution"]
    revised = resume(
        live_api,
        session,
        action="message",
        code='age = int(input())\nprint("YES" if age >= 18 else "NO")',
    )
    waiting_for(revised, "student_action")
    assert not revised["full_solution"]
    confirmation = (
        r"\b(?:верн|коррект|правильн|соответству|нет ошиб|ошиб\w* (?:нет|не))"
    )
    assert re.search(confirmation, revised["hint"], re.I), revised["hint"]
    finished = resume(
        live_api, session, action="finish", want_chat=False, want_extra=False
    )
    assert finished["final_status"] == "finished"
    profile = json_response(live_api.get(f"/students/{session}/profile"))
    assert [event["type"] for event in profile["events"]].count("new_attempt") == 1


def test_p2_leetcode_dialogue_and_extra_assignment(
    live_api: httpx.Client, live_checkpoints: Path
):
    if not os.getenv("CODE_MENTOR_MCP_URL") or not os.getenv("CODE_MENTOR_MCP_TOOL"):
        pytest.skip(
            "Set CODE_MENTOR_MCP_URL and CODE_MENTOR_MCP_TOOL for live practice"
        )
    session = uuid4().hex
    practice = json_response(
        live_api.post(
            "/sessions",
            json={
                "session_id": session,
                "student_id": session,
                "mode": "practice",
                "topic": "Поиск",
            },
        )
    )
    task = waiting_for(practice, "solve_generated_task")["problem"]
    assert task == practice["generated_task"] and re.search("[а-я]", task)
    assert "Демо-задание" not in task and not practice["full_solution"]
    explain = resume(live_api, session, action="message", text="Что такое индекс?")
    prompt = waiting_for(explain, "tutoring_reply")
    assert (
        prompt["stage"] == "solve_generated_task"
        and "индекс" in prompt["message"].lower()
    )
    assert explain["hints_given"] == 0 and not explain["full_solution"]
    first = resume(
        live_api, session, action="message", code="def solve(nums)\n    return nums[0]"
    )
    assert_reviewed_hint(first, 1, live_checkpoints)
    extra = resume(live_api, session, action="finish", want_chat=False, want_extra=True)
    next_task = waiting_for(extra, "solve_generated_task")["problem"]
    assert next_task == extra["generated_task"] and next_task.strip()
    assert not extra["hints_given"] and not extra["hint"] and not extra["full_solution"]
    deleted = live_api.delete(f"/sessions/{session}", params={"student_id": session})
    assert deleted.status_code == 204
    assert not json_response(live_api.get(f"/students/{session}/profile"))["events"]
