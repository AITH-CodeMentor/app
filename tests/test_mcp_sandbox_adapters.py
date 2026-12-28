"""Tests for external-service adapters without any network or Docker execution."""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import types
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from code_mentor.sandbox import DockerSandbox, DisabledSandbox
from code_mentor.tasks import MCPLeetCodeTaskProvider
from evals.handoff import load_lesson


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


@pytest.mark.parametrize("case,turn,alternative", [
    ("S11-L1", 2, "Сложи все числа списка."),
    ("S11-L1", 3, "Сложи все числа списка, учитывая повторы."),
    ("J07-L2", 10, "Найди максимум целых чисел. Пример: [-8, -3, -6]."),
    ("J10-L2", 5, "Найди цену по ключу и сравни её с ценой по позиции списка."),
    ("S10-L2", 5, "Выведи элемент на заданной позиции, считая с единицы."),
    ("J12-L3", 10, "Сравни частоты двух групп и обновляй словарь после каждого запроса."),
], ids=["S11-2", "S11-3", "J07", "J10", "S10", "J12"])
@pytest.mark.parametrize("has_match", [True, False])
def test_chat_checks_statements_before_replacing_task(monkeypatch, case, turn, alternative, has_match):
    from code_mentor.llm import DemoMentor, Ranking
    from code_mentor.subflows import Subflows

    lesson = load_lesson(case)
    target = next(t for t in lesson["turns"] if t["number"] == turn)
    previous = next((t["reply"] for t in lesson["turns"] if t["number"] == turn - 1), "")
    args = target["pick_task"]
    previous_id = "old-task"
    wrong = target["task_id"]
    # Keep the original text so matching a title or a tag alone reproduces the failure.
    choices = {wrong: target["reply"]}
    if has_match:
        choices["other"] = alternative
    search = {"problems": {"questions": [
        {"titleSlug": slug, "topicTags": [args["topic"]], "difficulty": "Easy"}
        for slug in [previous_id, *choices]
    ]}}
    responses = [_response(search), _response(search)] + [
        _response({"problem": {"titleSlug": slug, "content": f"<p>{text}</p>", "hints": ["hidden"]}})
        for slug, text in choices.items()
    ]
    calls = _fake_mcp(monkeypatch, responses=responses)
    compared = []

    class Ranker(DemoMentor):
        def rank_tasks(self, payload):
            assert payload["request"] == target["text"]
            assert payload["previous"] == previous
            assert previous_id not in payload["choices"]
            if "statements" not in payload:
                return Ranking(task_ids=list(choices))
            assert payload["recent_correct_programs"] == ["PRIVATE verified program"]
            statements = payload["statements"]
            compared.append(statements)
            assert set(statements) == set(choices) and "hidden" not in str(statements)
            assert payload["progress"] == lesson["progress_before"]
            return Ranking(task_ids=["invented", previous_id] + [
                key for key, statement in statements.items() if alternative in statement
            ])

    provider = MCPLeetCodeTaskProvider("http://localhost/mcp", "search_problems")
    flows = Subflows(Ranker(), None, None, provider)
    result = flows.select_candidate(dict(
        task_concept=args["topic"], keyword=args["keyword"], previous_id=previous_id,
        previous_task=previous, request=target["text"], recent=[{"student": "PRIVATE"}],
        profile={"llm_analysis": {}, "learning_progress": lesson["progress_before"], "events": [
            {"payload": {"source": "review_code", "grade": "correct", "observation": "PRIVATE verified program"}},
            {"payload": {"source": "review_code", "grade": "partial", "observation": "other"}},
            {"payload": {"source": "grade_user_topic", "grade": "demonstrated", "observation": "other"}},
        ]},
    ))
    assert len(compared) == 1
    assert "PRIVATE" not in str(calls) and target["text"] not in str(calls)
    assert [c[2]["titleSlug"] for c in calls if c[:2] == ("call_tool", "get_problem")] == list(choices)
    if has_match:
        assert result["task_id"] == "other" and alternative in result["selected"].problem
    else:
        assert "refusal" in result and "selected" not in result
        discussion = result["refusal"]
        assert "твоё правило" not in discussion
        if case == "S10-L2":
            assert "второй элемент" in discussion and "индекс" in discussion
        elif case == "J10-L2":
            assert "индексу 0" in discussion and "ключу 0" in discussion
        elif case == "J07-L2":
            assert "−6, −2 и −6" in discussion and "максимум" in discussion
        elif case == "S11-L1":
            assert "сумму" in discussion and "все три числа" in discussion


@pytest.mark.parametrize("topic,keywords,concepts", [
    ("array", ["sum of list", "sum all elements", "sum"], ["сумм"]),
    ("array", ["find maximum element", "maximum element", "largest element"], ["максимум"]),
    ("array", ["index", "position", "nth element"], ["индекс", "значение"]),
    ("hash-table", ["key lookup", "keys", "index"], ["индекс", "ключ"]),
    ("hash-table", ["frequency", "count frequencies", "frequency"], ["частот"]),
])
def test_repeat_no_match_keeps_the_requested_operation_in_the_discussion(topic, keywords, concepts):
    from code_mentor.subflows import _no_match

    recent = []
    for keyword in keywords:
        message = _no_match({
            "task_concept": topic, "keyword": keyword, "previous_task": "Предыдущая задача",
            "profile": {}, "recent": recent,
        })
        assert message not in [turn["mentor"] for turn in recent]
        assert "не нашлось" in message and "?" in message and any(ch.isdigit() for ch in message)
        assert all(term in message.lower() for term in concepts)
        recent.append({"mentor": message})


def test_repeat_sum_discussion_invites_a_program_after_a_manual_prediction():
    from code_mentor.subflows import _no_match

    state = {
        "task_concept": "array", "keyword": "sum all elements",
        "previous_task": "Префиксные суммы", "profile": {},
    }
    first = _no_match(state)
    state["recent"] = [{"mentor": first}]
    state["request"] = "Получится 7. Я могу сложить вручную, но пока теряюсь, как это записать в Python."
    second = _no_match(state)
    assert "Python" in second and "попытк" in second and "сумм" in second
    assert "Какую сумму" not in second and "sum(" not in second
    state["recent"].append({"mentor": second})
    assert "Какую сумму" not in _no_match(state)


def test_missing_key_discussion_does_not_switch_to_list_positions():
    from code_mentor.subflows import _no_match

    reply = _no_match({
        "task_concept": "hash-table", "keyword": "key lookup missing key",
        "previous_task": "Частоты букв", "profile": {},
    })
    assert "ключ" in reply and "нет" in reply and "индекс" not in reply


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
            if "statements" in payload:
                assert payload["choices"] == ["third"]
                assert "largest" in payload["statements"]["third"]
            else:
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
    state = service.tutor.state("chat")
    assert state["task"] == result["generated_task"] == state["reply"]
    assert state["submission"] == state["pending_code"] == ""
    assert state["lesson"]["task_id"] == "third" and state["lesson"]["attempt"] == 1
    assert [c[2]["titleSlug"] for c in calls if c[:2] == ("call_tool", "get_problem")] == ["first", "third"]


def test_statement_comparison_bounded_and_only_readable_tasks_eligible(monkeypatch):
    slugs = [f"task-{i}" for i in range(7)]
    search = {"problems": {"questions": [
        {"titleSlug": slug, "difficulty": "Easy", "topicTags": ["array"]} for slug in slugs
    ]}}
    calls = _fake_mcp(monkeypatch, responses=[
        _response(search),
        _response({"problem": {"titleSlug": slugs[0], "content": "locked", "paidOnly": True}}),
        _response({"problem": {"titleSlug": slugs[1], "content": "wrong", "difficulty": "Hard"}}),
        _response({"problem": {"titleSlug": slugs[6], "content": "swapped"}}),
        _response({"problem": {"titleSlug": slugs[3], "content": ""}}),
        _response({"problem": {"titleSlug": slugs[4], "content": "<p>Return the sum</p>"}}),
    ])
    compared = []
    provider = MCPLeetCodeTaskProvider("http://localhost/mcp", "search_problems")
    result = provider.select_task("array", {}, rank=lambda _: ["unknown", slugs[0], *slugs],
                                  verify=lambda items: compared.append(items) or slugs)
    assert [c[2]["titleSlug"] for c in calls[3:]] == slugs[:5]
    assert compared == [{"task-4": "task-4\n\nReturn the sum"}]
    assert result.task_id == "task-4"


@pytest.mark.parametrize("slug", ["single", ""])
@pytest.mark.parametrize("accept", [False, True])
def test_custom_tool_compares_only_its_one_statement(monkeypatch, slug, accept):
    from code_mentor.tasks import NoMatchingTask

    calls = _fake_mcp(monkeypatch, structured={
        "id": slug, "problem": "<p>Find the sum.</p>", "hints": ["hidden"],
    })
    provider = MCPLeetCodeTaskProvider("http://localhost/mcp", "single_task")
    compared = []

    def verify(statements):
        compared.append(statements)
        return list(statements) if accept else ["invented"]

    if accept:
        task = provider.select_task("array", {"name": "PRIVATE"}, verify=verify)
        assert task.problem == "Find the sum." and task.task_id == slug
    else:
        with pytest.raises(NoMatchingTask):
            provider.select_task("array", {"name": "PRIVATE"}, verify=verify)
    assert compared == [{slug or "candidate": "Find the sum."}]
    assert calls[2:] == [("call_tool", "single_task", {"topic": "array"})]


def test_missing_baseline_requests_clarification_without_composing(monkeypatch, tmp_path, scripted_intents):
    from code_mentor.llm import DemoMentor, Ranking
    from code_mentor.profile import StudentProfileStore
    from code_mentor.service import MentorService

    class Ranker(DemoMentor):
        def rank_tasks(self, data):
            assert not data["previous"] and not data["progress"]
            assert "попроще" in data["request"]
            assert data["statements"] == {"unknown": "Find the largest element"}
            return Ranking(task_ids=[])

        def compose_assignment(self, data):
            pytest.fail("No grounded baseline for this comparison")

    _fake_mcp(monkeypatch, structured={"id": "unknown", "problem": "Find the largest element"})
    tasks = MCPLeetCodeTaskProvider("http://localhost/mcp", "single_task")
    service = MentorService(Ranker(), StudentProfileStore(tmp_path / "p.db"), task_provider=tasks)
    result = service.start("chat", "me", "chat", text="Дай другую задачу попроще")
    assert result["generated_task"] == ""
    assert "Что ты уже умеешь" in result["waiting_for"][0]["value"]["message"]


def test_slow_verification_obeys_provider_deadline(monkeypatch):
    _fake_mcp(monkeypatch, structured={"problem": "Find the largest element"})
    provider = MCPLeetCodeTaskProvider("http://localhost/mcp", "single_task", timeout=0.1)
    release = threading.Event()
    done = threading.Event()

    def verify(items):
        release.wait(3)
        done.set()
        return list(items)

    try:
        with pytest.raises(RuntimeError, match="время ожидания"):
            provider.select_task("array", {}, verify=verify)
        assert not done.is_set()
    finally:
        release.set()


@pytest.mark.parametrize("bad", [{"problems": None}, {"unexpected": "metadata"}])
def test_chat_malformed_catalog_is_a_provider_failure(monkeypatch, bad):
    from code_mentor.llm import DemoMentor
    from code_mentor.subflows import Subflows

    _fake_mcp(monkeypatch, structured=bad)
    tasks = MCPLeetCodeTaskProvider("http://localhost/mcp", "search_problems")
    with pytest.raises(RuntimeError, match="проверить ответ"):
        Subflows(DemoMentor(), None, None, tasks).select_candidate({"task_concept": "array", "profile": {}})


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
