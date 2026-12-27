"""Tests for external-service adapters without any network or Docker execution."""
from __future__ import annotations

import asyncio
import json
import sys
import types
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from code_mentor.sandbox import DockerSandbox, DisabledSandbox
from code_mentor.tasks import MCPLeetCodeTaskProvider


def _fake_mcp(monkeypatch, *, structured=None, text=None, is_error=False, responses=None):
    calls = []
    root = types.ModuleType("mcp")
    root.__path__ = []
    client = types.ModuleType("mcp.client")
    client.__path__ = []
    http = types.ModuleType("mcp.client.streamable_http")

    @asynccontextmanager
    async def streamablehttp_client(url):
        calls.append(("connect", url))
        yield "read_channel", "write_channel", None

    class Session:
        def __init__(self, read, write):
            assert (read, write) == ("read_channel", "write_channel")
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False
        async def initialize(self):
            calls.append(("initialize",))
        async def call_tool(self, name, arguments):
            calls.append(("call_tool", name, arguments))
            if responses is not None:
                return responses.pop(0)
            return SimpleNamespace(isError=is_error, structuredContent=structured,
                content=[SimpleNamespace(text=text)] if text is not None else [])

    root.ClientSession = Session
    http.streamablehttp_client = streamablehttp_client
    for name, module in {"mcp": root, "mcp.client": client,
                         "mcp.client.streamable_http": http}.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def _response(data):
    return SimpleNamespace(is_error=False, structured_content=None,
                           content=[SimpleNamespace(text=json.dumps(data))])


def test_search_fetches_only_matching_public_tasks_and_keeps_math(monkeypatch):
    search = {"problems": {"questions": [
        {"titleSlug": "locked", "difficulty": "Easy", "topicTags": ["array"], "isPaidOnly": True},
        {"titleSlug": "hard", "difficulty": "Hard", "topicTags": ["array"]},
        {"titleSlug": "wrong-topic", "difficulty": "Easy", "topicTags": ["tree"]},
        {"titleSlug": "two-sum", "difficulty": "Easy", "topicTags": ["array", "hash-table"]},
    ]}}
    task = {"problem": {
        "titleSlug": "two-sum", "title": "Two Sum",
        "content": "<p>Find <code>nums</code>.</p><pre>Input: 2 3\nOutput: 5</pre>"
                   "<p>n &lt;= 10<sup>5</sup></p>",
        "hints": ["secret hint"], "codeSnippets": [{"code": "secret code"}],
    }}
    calls = _fake_mcp(monkeypatch, responses=[_response(search), _response(task)])
    provider = MCPLeetCodeTaskProvider("http://localhost/mcp", "search_problems")
    result = provider.select_task("списки", {"student_id": "private"})
    assert calls[2:] == [
        ("call_tool", "search_problems", {"tags": ["array"], "difficulty": "EASY", "limit": 10}),
        ("call_tool", "get_problem", {"titleSlug": "two-sum"}),
    ]
    assert result.task_id == "two-sum"
    assert "Input: 2 3\nOutput: 5" in result.problem
    assert "n <= 10^(5)" in result.problem
    assert "secret" not in result.problem and "<code>" not in result.problem


def test_chat_ranking_cannot_choose_previous_or_invented_task(monkeypatch, tmp_path, scripted_intents):
    from code_mentor.llm import DemoMentor, Ranking
    from code_mentor.profile import StudentProfileStore
    from code_mentor.service import MentorService

    class Ranker(DemoMentor):
        def rank_tasks(self, payload):
            if not payload["previous"]:
                return Ranking(task_ids=["first"])
            assert payload["request"] == "Дай другую задачу попроще"
            assert set(payload["choices"]) == {"second", "third"}
            return Ranking(task_ids=["invented", "first", "third"])

    search = {"problems": {"questions": [
        {"titleSlug": slug, "difficulty": "Easy", "topicTags": ["array"]}
        for slug in ("first", "second", "third")
    ]}}
    calls = _fake_mcp(monkeypatch, responses=[
        _response(search),
        _response({"problem": {"titleSlug": "first", "content": "<p>Find all duplicates</p>"}}),
        _response(search),
        _response({"problem": {"titleSlug": "third", "content": "<p>Find the largest element</p>"}}),
    ])
    tasks = MCPLeetCodeTaskProvider("http://localhost/mcp", "search_problems")
    service = MentorService(Ranker(), StudentProfileStore(tmp_path / "p.db"), task_provider=tasks)
    service.start("chat", "me", "chat", topic="списки")
    service.resume("chat", {"action": "message", "code": "print(2)"})
    result = service.resume("chat", {"action": "message", "text": "Дай другую задачу попроще"})
    assert result["hints_given"] == 0
    assert "largest" in result["generated_task"]
    assert [c[2]["titleSlug"] for c in calls if c[:2] == ("call_tool", "get_problem")] == ["first", "third"]


def test_focused_search_stays_on_topic_and_filters_before_ranking(monkeypatch):
    general = {"titleSlug": "two-sum", "title": "Two Sum", "difficulty": "Easy", "topicTags": ["array"]}
    focused = {**general, "titleSlug": "running-sum", "title": "Running Sum"}
    calls = _fake_mcp(monkeypatch, responses=[
        _response({"problems": {"questions": [general]}}),
        _response({"problems": {"questions": [
            focused, {**focused, "titleSlug": "unrelated", "topicTags": ["tree"]},
            {**focused, "titleSlug": "private", "isPaidOnly": True},
        ]}}),
        _response({"problem": {"titleSlug": "running-sum", "content": "<p>Return running sums</p>"}}),
    ])
    provider = MCPLeetCodeTaskProvider("http://localhost/mcp", "search_problems")
    seen = []
    task = provider.select_task("array", {}, keyword="Sum of array", rank=lambda ids: seen.extend(ids) or ids)
    assert calls[3][2] == {**calls[2][2], "searchKeywords": "sum of array"}
    assert seen == ["running-sum", "two-sum"]
    assert task.task_id == "running-sum"


def test_search_skips_empty_premium_content_and_retries_network_reset(monkeypatch):
    monkeypatch.setattr("code_mentor.leetcode.random.shuffle", lambda items: None)
    search = {"problems": {"questions": [
        {"titleSlug": slug, "difficulty": "Easy", "topicTags": ["stack"]}
        for slug in ("locked", "valid-parentheses")
    ]}}
    calls = _fake_mcp(monkeypatch, responses=[
        SimpleNamespace(is_error=True, content=[SimpleNamespace(text="ECONNRESET")]),
        _response(search),
        _response({"problem": {"titleSlug": "locked", "content": None}}),
        _response({"problem": {"titleSlug": "valid-parentheses", "content": "<p>Check brackets</p>"}}),
    ])
    result = MCPLeetCodeTaskProvider("http://localhost/mcp", "search_problems").select_task("Стек", {})
    assert result.task_id == "valid-parentheses"
    assert calls[2] == calls[3]
    assert len(calls) == 6


@pytest.mark.parametrize(("concept", "tag"), [
    ("Поиск", "binary-search"), ("Хеш-таблицы", "hash-table"),
    ("Стек", "stack"), ("loops.range_bounds", "simulation"), ("python_syntax", "simulation"),
])
def test_missing_results_fail_without_demo_or_other_topics(monkeypatch, concept, tag):
    calls = _fake_mcp(monkeypatch, responses=[_response({"problems": {"questions": []}})])
    with pytest.raises(ValueError, match="нет доступной задачи"):
        MCPLeetCodeTaskProvider("http://localhost/mcp", "search_problems").select_task(concept, {})
    assert calls[-1][2]["tags"] == [tag]


def test_mcp_timeout_bounds_the_whole_operation(monkeypatch):
    async def stalled(concept):
        await asyncio.Event().wait()

    provider = MCPLeetCodeTaskProvider("http://localhost/mcp", "search_problems", timeout=0.02)
    monkeypatch.setattr(provider, "_select", stalled)
    with pytest.raises(RuntimeError, match="время ожидания"):
        provider.select_task("списки", {})


def test_mcp_adapter_reads_structured_task(monkeypatch):
    calls = _fake_mcp(monkeypatch, structured={"problem": "Реши задачу о циклах", "id": "task-123"})
    provider = MCPLeetCodeTaskProvider("https://example.invalid/mcp", "select_python_task", "concept")
    task = provider.select_task("циклы", {})
    assert task.problem == "Реши задачу о циклах"
    assert task.task_id == "task-123" and task.source == "mcp_leetcode"
    assert calls == [
        ("connect", "https://example.invalid/mcp"), ("initialize",),
        ("call_tool", "select_python_task", {"concept": "циклы"}),
    ]


def test_mcp_adapter_falls_back_to_text_json(monkeypatch):
    _fake_mcp(monkeypatch, text=json.dumps({"description": "Ввести два числа", "slug": "sum"}))
    task = MCPLeetCodeTaskProvider("https://example.invalid", "task").select_task("сложение", {})
    assert task.problem == "Ввести два числа"
    assert task.task_id == "sum"


def test_mcp_adapter_accepts_plain_text_but_not_empty(monkeypatch):
    _fake_mcp(monkeypatch, text="Напиши функцию сложения")
    task = MCPLeetCodeTaskProvider("https://example.invalid", "task").select_task("math", {})
    assert task.problem == "Напиши функцию сложения"


def test_mcp_adapter_rejects_provider_error(monkeypatch):
    _fake_mcp(monkeypatch, is_error=True, text="downstream failure")
    with pytest.raises(RuntimeError, match="MCP returned a tool error"):
        MCPLeetCodeTaskProvider("https://example.invalid", "task").select_task("math", {})


def test_mcp_adapter_rejects_empty_response(monkeypatch):
    _fake_mcp(monkeypatch)
    with pytest.raises(RuntimeError, match="empty task"):
        MCPLeetCodeTaskProvider("https://example.invalid", "task").select_task("math", {})


def test_mcp_sync_adapter_rejects_running_event_loop(monkeypatch):
    _fake_mcp(monkeypatch)
    provider = MCPLeetCodeTaskProvider("https://example.invalid", "task")
    async def inside_event_loop():
        with pytest.raises(RuntimeError, match="active event loop"):
            provider.select_task("math", {})
    asyncio.run(inside_event_loop())


def test_disabled_sandbox_never_executes_untrusted_code():
    code = "raise RuntimeError('must not run locally')"
    result = DisabledSandbox().run(code, [])
    assert result["status"] == "container_error"
    assert "disabled" in result["error"].lower()


def test_docker_sandbox_fails_closed_if_docker_missing(monkeypatch):
    import code_mentor.sandbox as sandbox
    monkeypatch.setattr(sandbox.shutil, "which", lambda binary: None)
    result = DockerSandbox().run("print('unsafe')", [{"input": "", "expected": "unsafe"}])
    assert result["status"] == "container_error"
    assert "Docker" in result["error"]
