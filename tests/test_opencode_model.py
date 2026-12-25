import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from code_mentor.llm import HintOutput, HintReviewOutput, OpenAIMentor
from code_mentor.opencode_model import OpenCodeModel


def cli_response(text, reason="stop"):
    events = [
        {"type": "step_start"},
        {"type": "text", "part": {"text": text}},
        {"type": "step_finish", "part": {"reason": reason}},
    ]
    return CompletedProcess([], 0, stdout="\n".join(map(json.dumps, events)))


def test_text_reply_uses_isolated_tool_free_session(monkeypatch):
    marker = "student input"
    monkeypatch.setenv("OPENAI_API_KEY", "local-server-key")

    def run(command, **options):
        config = Path(options["cwd"], "opencode.json").read_text()
        assert marker not in config and marker not in " ".join(command)
        assert "OPENAI_API_KEY" not in options["env"]
        assert json.loads(options["input"])["input"]["code"] == marker
        agent = command[command.index("--agent") + 1]
        assert json.loads(config)["agents"][agent]["permissions"] == [
            {"action": "*", "resource": "*", "effect": "deny"}
        ]
        return cli_response("Проверь границы диапазона.")

    monkeypatch.setattr("code_mentor.opencode_model.subprocess.run", run)
    writer = OpenCodeModel("openai/gpt-6-luna#low").with_structured_output(HintOutput, method="json_schema")
    result = writer.invoke([("system", "Hint"), ("human", json.dumps({"code": marker}))])
    assert result.hint == "Проверь границы диапазона."


@pytest.mark.parametrize("reason,leak", [("length", False), ("stop", "false")])
def test_truncated_or_mistyped_review_cannot_approve_a_hint(monkeypatch, reason, leak):
    verdict = json.dumps(
        {
            "leaks_solution": leak,
            "follows_hint_level": True,
            "reason": "internal",
            "revision_guidance": "",
        }
    )
    monkeypatch.setattr(
        "code_mentor.opencode_model.subprocess.run", lambda *a, **kw: cli_response(verdict, reason)
    )
    judge = OpenCodeModel("openai/gpt-6-luna#low").with_structured_output(
        HintReviewOutput, method="json_schema"
    )
    with pytest.raises(RuntimeError) as error:
        judge.invoke([("system", "Review"), ("human", "{}")])
    assert "internal" not in str(error.value)


def test_invalid_generation_gets_one_format_retry_but_review_fails_closed(monkeypatch):
    calls = []

    def run(command, **options):
        calls.append(json.loads(options["input"]))
        return cli_response("invalid response")

    monkeypatch.setattr("code_mentor.opencode_model.subprocess.run", run)
    mentor = OpenAIMentor(opencode_model="openai/gpt-6-luna#low")
    with pytest.raises(RuntimeError):
        mentor.diagnose({"problem": "Test", "code": "print(0)"})
    assert len(calls) == 2 and calls[0]["input"] == calls[1]["input"]
    calls.clear()
    with pytest.raises(RuntimeError):
        mentor.review_hint({"candidate_hint": "Test"})
    assert len(calls) == 1
