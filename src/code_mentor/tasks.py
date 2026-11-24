"""Adapter for the existing 'Создание условия задачи для студента (MCP LeetCode)' box.

There is no universal LeetCode MCP API: the server URL, tool name and argument
shape must be supplied by the owner of a concrete MCP server. This module
never claims that an unconfigured server has returned a real task.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class SelectedTask:
    problem: str
    source: str
    task_id: str = ""


class TaskProvider(Protocol):
    def select_task(self, concept: str, profile: dict[str, Any]) -> SelectedTask: ...


class UnconfiguredLeetCodeTaskProvider:
    def select_task(self, concept: str, profile: dict[str, Any]) -> SelectedTask:
        raise RuntimeError(
            "Блок MCP LeetCode не подключён. Настрой CODE_MENTOR_MCP_URL, "
            "CODE_MENTOR_MCP_TOOL и форму аргументов своего MCP-сервера."
        )


class DemoTaskProvider:
    """Static test fixture. NOT an actual LeetCode result."""
    def select_task(self, concept: str, profile: dict[str, Any]) -> SelectedTask:
        return SelectedTask(
            problem=f"Демо-задание по теме «{concept}»: прочитай два целых числа и выведи их сумму.",
            source="demo", task_id="demo-sum",
        )


class MCPLeetCodeTaskProvider:
    """Streamable HTTP MCP client. `tool_name` must match YOUR server's tools/list.

    Executing this adapter requires the optional package `mcp`. It assumes that
    the configured tool returns a task object containing `problem`, `description`,
    `content` or `question`. Configure the argument field for your server.
    """
    def __init__(self, url: str, tool_name: str, topic_arg: str = "topic"):
        if not url or not tool_name:
            raise ValueError("MCP URL and tool name must be nonempty")
        self.url, self.tool_name, self.topic_arg = url, tool_name, topic_arg

    async def _select(self, concept: str) -> SelectedTask:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        async with streamablehttp_client(self.url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(self.tool_name, {self.topic_arg: concept})
                if getattr(result, "isError", False):
                    raise RuntimeError(f"MCP returned a tool error: {result}")
                data = getattr(result, "structuredContent", None)
                if not isinstance(data, dict):
                    texts = [getattr(item, "text", "") for item in result.content]
                    raw = "\n".join(x for x in texts if x).strip()
                    if not raw:
                        raise RuntimeError("MCP tool returned an empty task")
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        data = {"problem": raw}
                if isinstance(data, list) and data:
                    data = data[0]
                if not isinstance(data, dict):
                    raise ValueError("MCP tool must return a task object")
                problem = next((str(data[key]).strip() for key in
                    ("problem", "description", "question", "content") if data.get(key)), "")
                if not problem:
                    raise ValueError("MCP task response is missing problem/description")
                return SelectedTask(problem=problem, source="mcp_leetcode",
                                    task_id=str(data.get("id", data.get("slug", ""))))

    def select_task(self, concept: str, profile: dict[str, Any]) -> SelectedTask:
        # The provided MentorService exposes sync methods; FastAPI calls them in a
        # worker thread. For a fully async backend replace this with await _select.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._select(concept))
        raise RuntimeError("MCP sync adapter cannot run inside an active event loop")
