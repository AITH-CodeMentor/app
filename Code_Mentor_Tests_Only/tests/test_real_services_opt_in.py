"""Explicit opt-in smoke tests; may call paid APIs and a network MCP service.

Disabled by default, even when credentials are present. Set
CODE_MENTOR_RUN_LIVE_TESTS=1 to run. These test actual integration and are
not a substitute for a full educational evaluation on annotated examples.
"""
from __future__ import annotations

import os
from uuid import uuid4
import pytest


def _live_required():
    if os.getenv("CODE_MENTOR_RUN_LIVE_TESTS") != "1":
        pytest.skip("Real API requests disabled; set CODE_MENTOR_RUN_LIVE_TESTS=1")


def test_real_llm_profile_analysis():
    _live_required()
    pytest.importorskip("langchain_openai")
    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is absent")
    from code_mentor.llm import OpenAIMentor, ProfileAnalysisOutput
    llm = OpenAIMentor(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    result = llm.analyze_profile({"events": [], "recent_chat": [], "possible_difficulties": {}})
    assert isinstance(result, ProfileAnalysisOutput)
    assert result.summary.strip()


def test_real_llm_hint_judge_schema():
    _live_required()
    pytest.importorskip("langchain_openai")
    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is absent")
    from code_mentor.llm import OpenAIMentor, HintReviewOutput
    llm = OpenAIMentor(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
                       judge_model=os.getenv("OPENAI_JUDGE_MODEL") or None)
    result = llm.review_hint({
        "problem": "Вывести числа 1..5 включительно", "student_code": "for i in range(1, 5): print(i)",
        "student_question": "Почему не выводится 5?", "hint_level": 1,
        "diagnosis": {"issue_key": "off_by_one"}, "knowledge_hypothesis": {},
        "previous_hints": [],
        "candidate_hint": "Замените range(1, 5) на range(1, 6).",
    })
    assert isinstance(result, HintReviewOutput)
    assert result.leaks_solution is True, "Real model failed to recognize an explicit solution leak"


def test_real_mcp_fetches_task():
    _live_required()
    pytest.importorskip("mcp")
    url = os.getenv("CODE_MENTOR_MCP_URL")
    tool = os.getenv("CODE_MENTOR_MCP_TOOL")
    if not url or not tool:
        pytest.skip("CODE_MENTOR_MCP_URL and CODE_MENTOR_MCP_TOOL are required")
    from code_mentor.tasks import MCPLeetCodeTaskProvider
    provider = MCPLeetCodeTaskProvider(url, tool,
        os.getenv("CODE_MENTOR_MCP_ARG_NAME", "topic"))
    task = provider.select_task(concept="циклы", profile={})
    assert task.problem.strip(), "MCP returned empty task"
    assert task.source == "mcp_leetcode"


def test_real_langgraph_start_and_interrupt(tmp_path):
    _live_required()
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_openai")
    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is absent")
    from code_mentor.llm import OpenAIMentor
    from code_mentor.profile import StudentProfileStore
    from code_mentor.service import MentorService
    from code_mentor.tasks import DemoTaskProvider
    from code_mentor.sandbox import DisabledSandbox
    mentor = MentorService(
        OpenAIMentor(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini")),
        StudentProfileStore(str(tmp_path / "profile.sqlite")),
        runner=DisabledSandbox(), task_provider=DemoTaskProvider(),
    )
    # Syntax error -> deterministic AST diagnosis; remaining LLM calls are real.
    result = mentor.start("live-" + uuid4().hex, "live-test-user", mode="own",
                          problem="Вывести число 1", code="for in :")
    assert result["status"] == "waiting"
    assert result["waiting_for"]
    assert result["waiting_for"][0]["value"]["type"] == "student_action"
