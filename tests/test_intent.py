import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from code_mentor.api import app
from code_mentor.intent import BLOCKED, CLARIFY, UNAVAILABLE, Intent, TurnIntent
from code_mentor.llm import OpenAIMentor


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setenv("CODE_MENTOR_MODE", "mock")
    monkeypatch.setenv("CODE_MENTOR_CHECKPOINT_DB", str(tmp_path / "chat.db"))
    monkeypatch.setenv("CODE_MENTOR_PROFILE_DB", str(tmp_path / "profile.db"))
    with TestClient(app) as client:
        start = (
            client.post(
                "/sessions",
                json={
                    "mode": "chat",
                    "session_id": "chat",
                    "student_id": "me",
                    "problem": "Выведи 1",
                    "code": "print(2)",
                },
            )
            .raise_for_status()
            .json()
        )
        assert start["hints_given"] == 1
        yield client, app.state.mentor


def send(client, text, turn="repeat", **fields):
    return (
        client.post(
            "/sessions/chat/resume",
            json={
                "answer": {"action": "message", "text": text, "turn_id": turn, **fields},
            },
        )
        .raise_for_status()
        .json()
    )


def interpreted(**changes):
    return {
        "intents": ["request_hint"],
        "restrictions": [],
        "code_role": "none",
        "has_learning_evidence": False,
        "needs_clarification": False,
        "confusion_topic": None,
        "solution_quote": None,
        **changes,
    }


@pytest.mark.parametrize(
    ("prediction", "reply"),
    [
        (interpreted(intents=["request_solution"], solution_quote="earlier message"), CLARIFY),
        (interpreted(intents=["request_hint", "request_solution"], solution_quote="message"), CLARIFY),
        (
            interpreted(intents=["request_solution"], restrictions=["no_solution"], solution_quote="message"),
            CLARIFY,
        ),
        (interpreted(restrictions=["no_hints"]), CLARIFY),
        (interpreted(needs_clarification=True), CLARIFY),
        (interpreted(intents=[]), CLARIFY),
        (interpreted(intents=["invented"]), UNAVAILABLE),
        (interpreted(unexpected=True), UNAVAILABLE),
        (None, UNAVAILABLE),
    ],
)
def test_invalid_or_ambiguous_intent_ends_turn_before_tools(chat, monkeypatch, prediction, reply):
    client, service = chat
    before = service.tutor.state("chat")
    profile = service.profile("me")
    classify = Mock(return_value=prediction)
    monkeypatch.setattr(service.tutor.llm, "interpret_student_message", classify)
    result = send(client, "message")
    assert result == send(client, "message")
    assert result["waiting_for"][0]["value"]["message"] == reply
    classify.assert_called_once()
    after = service.tutor.state("chat")
    assert not after["calls"] and not after["classification"]
    assert after["lesson"] == before["lesson"] and after["history"] == before["history"]
    assert service.profile("me") == profile


def test_guard_stops_attachment_before_llm_and_preserves_chat(chat, monkeypatch):
    client, service = chat
    scanner = Mock(return_value=True)
    monkeypatch.setitem(sys.modules, "code_mentor.guard", SimpleNamespace(is_injection=scanner))
    llm = OpenAIMentor.__new__(OpenAIMentor)
    llm.model = Mock()
    monkeypatch.setattr(service.tutor, "llm", llm)
    original = service.tutor.state("chat")
    response = send(client, "check file", attachment="untrusted content")
    scanner.assert_called_once_with("check file\n\nuntrusted content")
    llm.model.with_structured_output.assert_not_called()
    assert response["waiting_for"][0]["value"]["message"] == BLOCKED
    assert service.tutor.state("chat")["history"] == original["history"]


def test_classifier_uses_strict_schema_and_keeps_context_out_of_instructions(monkeypatch):
    monkeypatch.setitem(sys.modules, "code_mentor.guard", SimpleNamespace(is_injection=lambda _: False))
    llm = OpenAIMentor.__new__(OpenAIMentor)
    llm.model = Mock()
    structured = llm.model.with_structured_output.return_value
    payload = {"message": "a new message", "history": [{"student": "an older message"}]}
    structured.invoke.return_value = TurnIntent(
        **interpreted(
            intents=["propose_idea", "request_hint"],
            restrictions=["no_solution"],
            has_learning_evidence=True,
        )
    )
    result = llm.interpret_student_message(payload)
    assert result.intents == [Intent.PROPOSE_IDEA, Intent.REQUEST_HINT]
    llm.model.with_structured_output.assert_called_once_with(TurnIntent, method="json_schema", strict=True)
    system, human = structured.invoke.call_args.args[0]
    assert system[0] == "system"
    assert "a new message" not in system[1] and "an older message" not in system[1]
    assert human[0] == "human" and json.loads(human[1]) == payload


def test_restrictions_reach_hint_and_judge_once_per_turn(chat, monkeypatch):
    client, service = chat
    llm = service.tutor.llm
    classify = Mock(side_effect=[interpreted(restrictions=["no_code"]), interpreted()])
    generate = Mock(wraps=llm.hint)
    judge = Mock(wraps=llm.review_hint)
    monkeypatch.setattr(llm, "interpret_student_message", classify)
    monkeypatch.setattr(llm, "hint", generate)
    monkeypatch.setattr(llm, "review_hint", judge)
    message = "Направь меня, только словами."
    second = send(client, message)
    assert second["hints_given"] == 2 and second == send(client, message)
    assert send(client, "One more", "third")["hints_given"] == 3
    assert classify.call_count == 2
    for model in (generate, judge):
        requests = [call.args[0]["hint_request"] for call in model.call_args_list]
        assert requests == [
            {"message": message, "restrictions": ["no_code"]},
            {"message": "One more", "restrictions": []},
        ]
    assert "hint_request" not in service.tutor.state("chat")["lesson"]
