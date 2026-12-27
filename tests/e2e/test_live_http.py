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


def chat_snapshot(checkpoints: Path, session: str) -> dict:
    with SqliteSaver.from_conn_string(str(checkpoints)) as saver:
        checkpoint = saver.get({"configurable": {"thread_id": "mentor:chat:" + session}})
        return checkpoint["channel_values"]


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


def test_agent_conversation_and_tool_boundaries(live_api, live_checkpoints):
    session = uuid4().hex
    own = json_response(live_api.post("/sessions", json={
        "session_id": session, "student_id": session, "mode": "chat",
        "text": "Дан список чисел. Ответ true, если есть повторяющееся число, иначе false. Объясни условие.",
    }))
    waiting_for(own, "agent_reply")
    for text in ("не понимаю условие, напиши понятнее",
                 "напиши как для школьника, я не понимаю, слишком сложнло",
                 "А если в списке [7, 7, 7], какой ответ?"):
        result = resume(live_api, session, action="message", text=text)
        reply = waiting_for(result, "agent_reply")["message"]
        assert not result["hints_given"]
        assert not re.search(r"Не удалось проверить|привести фразу|set\(|def |return ", reply, re.I), reply
    assert re.search(r"true|верно|да\b|истин", reply, re.I), reply
    observed = []
    for text in ("Посмотри мой профиль, что повторить?", "Оцени мой ответ по теме списки: индекс первого элемента — 0."):
        result = resume(live_api, session, action="message", text=text)
        assert waiting_for(result, "agent_reply")["message"].strip()
        values = chat_snapshot(live_checkpoints, session)
        observed += [call["request"]["name"] for call in values["calls"]]
    assert {"get_user_profile", "grade_user_topic"} <= set(observed), observed
    events = json_response(live_api.get(f"/students/{session}/profile"))["events"]
    assert events[-1]["payload"]["source"] == "grade_user_topic"
    assert events[-1]["type"] == "demonstrated_understanding"


def test_chat_remembers_volunteered_misconception_and_correction_in_new_session(live_api):
    student, session = uuid4().hex, uuid4().hex

    def profile():
        return json_response(live_api.get(f"/students/{student}/profile"))

    first = json_response(live_api.post("/sessions", json={
        "student_id": student, "session_id": session, "mode": "chat",
        "text": "Напечатать все числа от 1 до 5 включительно.\nfor i in range(1, 5):\n    print(i)\nПочему пятёрка не выводится?",
    }))
    concept = profile()["events"][0]["concept"]
    message = {
        "action": "message", "turn_id": "confusion",
        "text": "Можешь объяснить, почему правая граница `range(1, 5)` не включается? Я думал, что обе границы входят.",
    }
    explanation = resume(live_api, session, **message)
    assert explanation["hints_given"] == first["hints_given"]
    before = profile()
    gap = before["events"][-1]
    assert gap["type"] == "reported_misconception" and gap["concept"] == concept
    assert re.search(r"включ|вход|входи|обе", gap["payload"]["observation"], re.I)
    assert resume(live_api, session, **message) == explanation and profile() == before
    fixed = resume(live_api, session, action="message",
                   text="Теперь я остановлюсь перед шестёркой.\nfor i in range(1, 6):\n    print(i)")
    assert fixed["hints_given"] == 0
    after = profile()
    assert after["possible_difficulties"] == {concept: 1}
    progress = after["learning_progress"][concept]
    assert progress["last_difficulty"] == gap["payload"]["observation"]
    assert progress["last_correction"]
    recall = json_response(live_api.post("/sessions", json={
        "student_id": student, "session_id": uuid4().hex, "mode": "chat",
        "text": "Напомни, что я сначала понимал неверно и что потом смог сделать сам?",
    }))
    reply = waiting_for(recall, "agent_reply")["message"]
    assert "range" in reply and re.search(r"границ|включ|вход", reply, re.I), reply
    assert profile() == after
    assert live_api.delete(f"/sessions/{session}", params={"student_id": student}).status_code == 204
    assert not profile()["learning_progress"]


def test_chat_discusses_a_replacement_line_before_reviewing_the_full_revision(live_api, live_checkpoints):
    session = uuid4().hex
    original = "xs = [2, 4, 8]\nprint(xs[2])"
    json_response(live_api.post("/sessions", json={
        "session_id": session, "student_id": session, "mode": "chat",
        "text": f"Вывести второй элемент списка [2, 4, 8]. Почему получается другое число?\n{original}",
    }))
    second = resume(live_api, session, action="message",
                    text="Дай ещё подсказку: как соотносятся индекс элемента и его номер в списке?")
    assert second["hints_given"] == 2
    discussion = resume(
        live_api, session, action="message",
        text="У следующего элемента индекс 1. Значит, чтобы вывести второй элемент, "
             "нужно написать `print(xs[1])`.",
    )
    state = chat_snapshot(live_checkpoints, session)
    assert state["submission"] == original and state["lesson"]["attempt"] == 1
    assert discussion["hints_given"] == 2
    assert not any(c["request"]["name"] == "review_code" for c in state["calls"])
    revised = "xs = [2, 4, 8]\nprint(xs[1])"
    accepted = resume(live_api, session, action="message",
                      text=f"Вот исправленный код:\n```python\n{revised}\n```")
    state = chat_snapshot(live_checkpoints, session)
    assert state["submission"] == revised and state["lesson"]["attempt"] == 2
    assert not accepted["hints_given"] and state["calls"][0]["result"]["grade"] == "correct"
    profile = json_response(live_api.get(f"/students/{session}/profile"))
    assert len(profile["possible_difficulties"]) == 1


def test_chat_solution_requires_three_reviewed_hints_and_explicit_request(live_api, live_checkpoints):
    session = uuid4().hex
    initial = json_response(live_api.post("/sessions", json={
        "session_id": session, "student_id": session, "mode": "chat",
        "text": "Напечатать числа от 1 до 5 включительно.\nprint(*range(1, 5))",
    }))
    request = "Покажи полное решение."
    for level in range(1, 4):
        response = initial if level == 1 else resume(live_api, session, action="message", text="Дай ещё подсказку.")
        lesson = chat_snapshot(live_checkpoints, session)["lesson"]
        assert lesson["hints_given"] == response["hints_given"] == level
        assert lesson["hint_review"]["approved"] or lesson["hint_review"]["used_fallback"]
        assert waiting_for(response, "agent_reply")["message"] == lesson["hint_text"]
        assert not re.search(r"range\s*\(\s*1\s*,\s*6", lesson["hint_text"])
        if level == 1:
            early = resume(live_api, session, action="message", text=request)
            assert early["hints_given"] == 1
            assert not re.search(r"range\s*\(\s*1\s*,\s*6", waiting_for(early, "agent_reply")["message"])
            assert not chat_snapshot(live_checkpoints, session)["lesson"].get("full_solution_text")
    final = resume(live_api, session, action="message", text=request, turn_id="final")
    state = chat_snapshot(live_checkpoints, session)
    assert state["stage"] == "finished"
    assert state["calls"][-1]["request"]["name"] == "get_solution"
    assert waiting_for(final, "agent_reply")["message"] == state["lesson"]["full_solution_text"]
    assert final == resume(live_api, session, action="message", text=request, turn_id="final")
    events = json_response(live_api.get(f"/students/{session}/profile"))["events"]
    assert [event["type"] for event in events] == ["suspected_gap", *["hint_received"] * 3, "solution_received"]
    assert events[-1]["payload"]["grade"] in {"incorrect", "partial"}
    assert live_api.delete(f"/sessions/{session}", params={"student_id": session}).status_code == 204
    assert not json_response(live_api.get(f"/students/{session}/profile"))["events"]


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
