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


def _fake_mcp(monkeypatch, *, structured=None, text=None, is_error=False):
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
            return SimpleNamespace(isError=is_error, structuredContent=structured,
                content=[SimpleNamespace(text=text)] if text is not None else [])

    root.ClientSession = Session
    http.streamablehttp_client = streamablehttp_client
    for name, module in {"mcp": root, "mcp.client": client,
                         "mcp.client.streamable_http": http}.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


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
