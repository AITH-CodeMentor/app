"""Task providers for the existing MCP LeetCode assignment node."""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from typing import Any, Protocol

from . import leetcode
from .errors import InputError, ServiceError


@dataclass(frozen=True)
class SelectedTask:
    problem: str
    source: str
    task_id: str = ""


class TaskProvider(Protocol):
    def select_task(self, concept: str, profile: dict[str, Any]) -> SelectedTask: ...


class UnconfiguredLeetCodeTaskProvider:
    def select_task(self, concept: str, profile: dict[str, Any]) -> SelectedTask:
        raise ServiceError(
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


class MCPToolError(RuntimeError):
    pass


class NoMatchingTask(InputError):
    """The catalog answered but no statement qualified for publication."""


async def _rank(callback, candidates):
    # asyncio.run waits for its default executor on shutdown, even after wait_for
    # expires. A slow synchronous ranking must not hold up the provider timeout.
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return await asyncio.get_running_loop().run_in_executor(
            pool, copy_context().run, callback, candidates
        )
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


async def _verified_task(tasks, verify):
    if tasks:
        order = await _rank(verify, {key: task.problem for key, task in tasks.items()})
        for key in order:
            if key in tasks:
                return tasks[key]
    raise NoMatchingTask("LeetCode: нет доступной задачи по этой теме и сложности.")


async def _call_tool(session, name: str, arguments: dict) -> dict:
    from .tracing import mcp_call

    with mcp_call(name, arguments):
        return await _request_tool(session, name, arguments)


async def _request_tool(session, name: str, arguments: dict) -> dict:
    for attempt in range(2):
        result = await session.call_tool(name, arguments)
        failed = getattr(result, "is_error", False) or getattr(result, "isError", False)
        if not failed:
            break
        message = " ".join(getattr(item, "text", "") for item in result.content)
        if attempt or not any(error in message for error in (
            "ECONNRESET", "ETIMEDOUT", "before secure TLS connection was established",
        )):
            raise MCPToolError(f"MCP returned a tool error: {name}")
    data = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if data is None:
        raw = "\n".join(getattr(item, "text", "") for item in result.content).strip()
        if not raw:
            raise MCPToolError("MCP tool returned an empty task")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"problem": raw}
    if isinstance(data, list) and data:
        data = data[0]
    if not isinstance(data, dict):
        raise ValueError("MCP tool must return a task object")
    return data


class MCPLeetCodeTaskProvider:
    """Streamable HTTP provider for LeetCode search/detail or a single custom tool."""

    def __init__(self, url: str, tool_name: str, topic_arg: str = "topic", *,
                 detail_tool: str = "", difficulty: str = "EASY", limit: int = 10,
                 timeout: float = 15):
        if not url or not tool_name:
            raise ValueError("MCP URL and tool name must be nonempty")
        self.url, self.tool_name, self.topic_arg = url, tool_name, topic_arg
        self.detail_tool = detail_tool or ("get_problem" if tool_name == "search_problems" else "")
        self.difficulty = difficulty.upper()
        if self.difficulty not in {"EASY", "MEDIUM", "HARD"}:
            raise ValueError("CODE_MENTOR_MCP_DIFFICULTY must be EASY, MEDIUM or HARD")
        if not 1 <= limit <= 50 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("MCP limit must be 1–50 and timeout must be positive")
        self.limit = limit
        self.timeout = timeout

    @classmethod
    def from_env(cls):
        return cls(
            os.environ["CODE_MENTOR_MCP_URL"],
            os.environ["CODE_MENTOR_MCP_TOOL"],
            os.getenv("CODE_MENTOR_MCP_ARG_NAME", "topic"),
            detail_tool=os.getenv("CODE_MENTOR_MCP_DETAIL_TOOL", ""),
            difficulty=os.getenv("CODE_MENTOR_MCP_DIFFICULTY", "EASY"),
            limit=int(os.getenv("CODE_MENTOR_MCP_LIMIT", "10")),
            timeout=float(os.getenv("CODE_MENTOR_MCP_TIMEOUT", "15")),
        )

    async def _search(self, session, concept: str, rank=None, keyword="", verify=None) -> SelectedTask:
        try:
            topic = leetcode.search_filter(concept)
        except ValueError as exc:
            raise NoMatchingTask(str(exc)) from exc
        filters = {**topic, "difficulty": self.difficulty, "limit": self.limit}
        data = await _call_tool(session, self.tool_name, filters)
        slugs = leetcode.candidates(data, filters, self.limit)
        if self.tool_name == "search_problems" and "tags" in filters and re.fullmatch(r"[a-zA-Z -]{2,48}", keyword):
            focused = {**filters, "searchKeywords": keyword.casefold()}
            try:
                matches = await _call_tool(session, self.tool_name, focused)
                extras = leetcode.candidates(matches, filters, self.limit)
            except (MCPToolError, ValueError):
                if not slugs:
                    raise
            else:
                slugs = list(dict.fromkeys([*extras, *slugs]))
        if rank and slugs:
            order = await _rank(rank, tuple(slugs))
            slugs = list(dict.fromkeys(slug for slug in order if slug in slugs))
        last_error = None
        tasks = {}
        for slug in slugs[:5]:
            try:
                details = await _call_tool(session, self.detail_tool, {"titleSlug": slug})
            except MCPToolError as exc:
                last_error = exc
                continue
            detail = details.get("problem")
            if verify and isinstance(detail, dict) and str(detail.get("difficulty", self.difficulty)).upper() != self.difficulty:
                continue
            problem = leetcode.statement(details, slug)
            if problem:
                task = SelectedTask(problem=problem, source="mcp_leetcode", task_id=slug)
                if verify is None:
                    return task
                tasks[slug] = task
        if tasks:
            return await _verified_task(tasks, verify)
        if last_error:
            raise last_error
        raise NoMatchingTask("LeetCode: нет доступной задачи по этой теме и сложности.")

    async def _select(self, concept: str, rank=None, keyword="", verify=None) -> SelectedTask:
        from mcp import ClientSession
        try:
            from mcp.client.streamable_http import streamable_http_client
        except ImportError:
            from mcp.client.streamable_http import streamablehttp_client as streamable_http_client

        async with streamable_http_client(self.url) as (read, write, *_):
            async with ClientSession(read, write) as session:
                await session.initialize()
                if self.detail_tool:
                    return await self._search(session, concept, rank, keyword, verify)
                data = await _call_tool(session, self.tool_name, {self.topic_arg: concept})
                problem = next((data[key].strip() for key in
                    ("problem", "description", "question", "content")
                    if isinstance(data.get(key), str) and data[key].strip()), "")
                if not problem:
                    raise ValueError("MCP task response is missing problem/description")
                task_id = str(data.get("id") or data.get("slug") or "")
                if verify is None:
                    return SelectedTask(problem, "mcp_leetcode", task_id)
                problem = leetcode.statement_text(problem)
                if (not problem or data.get("isPaidOnly") or data.get("paidOnly")
                        or str(data.get("difficulty", self.difficulty)).upper() != self.difficulty):
                    raise NoMatchingTask("Нет доступной задачи.")
                task = SelectedTask(problem, "mcp_leetcode", task_id)
                # Some custom tools return plain text without a public ID.
                return await _verified_task({task_id or "candidate": task}, verify)

    def select_task(self, concept: str, profile: dict[str, Any], *, rank=None, keyword="", verify=None) -> SelectedTask:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("MCP sync adapter cannot run inside an active event loop")
        try:
            operation = (self._select(concept) if rank is None and not keyword and verify is None
                         else self._select(concept, rank, keyword, verify))
            return asyncio.run(asyncio.wait_for(operation, self.timeout))
        except TimeoutError as exc:
            raise ServiceError("MCP LeetCode: истекло время ожидания ответа.") from exc
        except (MCPToolError, ValueError):
            raise
        except Exception as exc:
            cause = exc
            while isinstance(cause, ExceptionGroup) and len(cause.exceptions) == 1:
                cause = cause.exceptions[0]
            if isinstance(cause, (MCPToolError, ValueError)):
                raise cause from exc
            raise ServiceError("Не удалось получить задачу. Проверьте подключение к MCP LeetCode.") from exc
