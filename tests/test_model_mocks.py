import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from code_mentor.llm import HintOutput, HintReviewOutput, OpenAIMentor


def test_hint_and_review_use_their_configured_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = Mock(spec_set=["with_structured_output"])
    reviewer = Mock(spec_set=["with_structured_output"])
    clients = {"writer": generator, "judge": reviewer}
    sdk = SimpleNamespace(ChatOpenAI=lambda *, model, temperature: clients[model])
    monkeypatch.setitem(sys.modules, "langchain_openai", sdk)

    hint = HintOutput(hint="Какие значения принимает счётчик?")
    verdict = HintReviewOutput(
        leaks_solution=False, follows_hint_level=True, reason="ok", revision_guidance=""
    )
    generator.with_structured_output.return_value.invoke.return_value = hint
    reviewer.with_structured_output.return_value.invoke.return_value = verdict
    mentor = OpenAIMentor(model="writer", judge_model="judge")

    request = {"level": 2, "student_code": 'print("маркер студента")'}
    candidate = mentor.hint(request)
    assert candidate == hint
    review_request = {"hint_level": 2, "candidate_hint": candidate.hint}
    assert mentor.review_hint(review_request) == verdict

    for client, schema, payload in (
        (generator, HintOutput, request),
        (reviewer, HintReviewOutput, review_request),
    ):
        client.with_structured_output.assert_called_once_with(
            schema, method="json_schema"
        )
        invoke = client.with_structured_output.return_value.invoke
        invoke.assert_called_once()
        system, human = invoke.call_args.args[0]
        assert system[0] == "system"
        assert human[0] == "human"
        assert json.loads(human[1]) == payload
        for text in payload.values():
            if isinstance(text, str):
                assert text not in system[1]
