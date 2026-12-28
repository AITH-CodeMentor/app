"""Independent tool graphs with lesson state checkpointed by the parent chat."""

from __future__ import annotations

import json
from contextvars import Context
from typing import TypedDict
from uuid import NAMESPACE_URL, uuid5

from langgraph.graph import END, START, StateGraph

from .graph import bind_steps, revision_context
from .rules import MAX_HINTS, merge_fields, syntax_correction, syntax_observation
from .state import MentorState
from .tasks import MCPLeetCodeTaskProvider, NoMatchingTask, SelectedTask, UnconfiguredLeetCodeTaskProvider
from .tracing import subflow_config


EARLY_SOLUTION = (
    "Пока рано показывать решение. Можешь попросить ещё подсказку или прислать исправленную программу."
)


class ProfileQuery(TypedDict, total=False):
    student_id: str
    stored: dict
    result: dict


class Answer(TypedDict, total=False):
    student_id: str
    profile: dict
    active_concept: str
    topic: str
    history: list[dict]
    text: str
    evidence: dict
    result: dict


class TaskSelection(MentorState, total=False):
    selected: SelectedTask
    request: str
    keyword: str
    recent: list[dict]
    previous_task: str
    previous_id: str
    refusal: str


def _discussion_examples(topic: str, terms: set[str]) -> tuple[str, ...]:
    """Move from a prediction to the student's own attempt on repeated searches."""
    if topic == "array":
        if "sum" in terms:
            return (
                "Возьмём для примера 2, 3 и 2. Какую сумму получим, если сложим все три числа, включая повторы?",
                "Попробуешь записать в Python, как получить одну общую сумму для списка [2, 3, 2]? "
                "Пришли свою попытку, даже если она не закончена.",
                "Разберём запись суммы для [2, 3, 2]. Что уже получается написать, а на каком месте нужна помощь?",
            )
        if terms & {"maximum", "max", "largest"}:
            return (
                "Для примера возьмём числа −6, −2 и −6. Какой максимум ожидаешь и почему?",
                "Попробуешь найти максимум списка [-3, -5, -7] в Python и прислать свою попытку?",
                "Как проверишь свой код поиска максимума на [-8, -4, -1]? Что ожидаешь увидеть?",
            )
        if terms & {"index", "position", "ordinal", "nth"}:
            return (
                "Для примера возьмём список [6, 2, 9]. Нужен второй элемент. Какой у него индекс и какое значение?",
                "Как запишешь в Python обращение по индексу к третьему элементу [6, 2, 9]? Какое значение ожидаешь?",
                "Пришлёшь свою попытку получить значение первого элемента [6, 2, 9] по индексу?",
            )
        if terms & {"traverse", "traversal", "iterate", "loop"}:
            return (
                "Попробуешь записать в Python только проход по списку [2, 3, 2]? Пришли даже неполный код.",
                "Какая часть обхода списка [2, 3, 2] пока вызывает вопрос? Можешь показать начало программы.",
            )
        return (
            "Для примера возьмём числа −6, −2 и −6. Какое действие со списком хочешь проверить?",
            "Можешь показать на примере списка [6, 2, 9], что уже получается записать в Python?",
        )
    if topic == "hash-table":
        if terms & {"missing", "absent", "membership"}:
            return (
                "В словаре {1: 20} нет ключа 2. Что хочешь получить при проверке наличия этого ключа?",
                "Как различишь ключ 1 со значением 0 и отсутствующий ключ 2 в словаре {1: 0}?",
                "Пришлёшь свою попытку проверить, есть ли ключ 2 в словаре {1: 20}?",
            )
        if terms & {"frequency", "frequencies", "count"}:
            return (
                "Для примера возьмём [2, 3, 2]. Какие пары ключей и значений ожидаешь в словаре частот?",
                "Попробуешь записать в Python, как получить словарь частот для [2, 3, 2]? Пришли свою попытку.",
                "Что вызывает вопрос при записи частот для [2, 3, 2]? Можно прислать даже незаконченный код.",
            )
        if terms & {"key", "keys", "lookup", "index"}:
            return (
                "Разберём пример: список [30, 40] и словарь {1: 30, 0: 50}. "
                "Что получишь по индексу 0 в списке и по ключу 0 в словаре?",
                "Как обратишься по индексу 1 в списке [12, 18] и по ключу 1 в словаре {1: 25, 0: 18} в Python?",
                "Пришлёшь свою попытку получить значения по ключу 0 в {1: 26, 0: 35} и индексу 0 в [17, 26]?",
            )
    return ()


def _no_match(s: TaskSelection) -> str:
    """Offer a discussion, never a substitute assignment or an inferred student answer."""
    prefix = "В подборке не нашлось подходящей задачи. "
    if not s.get("previous_task") and not s["profile"].get("learning_progress"):
        return prefix + "Что ты уже умеешь делать самостоятельно и что хочешь изменить в сложности?"

    terms = set(s.get("keyword", "").casefold().replace("-", " ").split())
    recent = {turn.get("mentor", "") for turn in s.get("recent", [])[-2:]}
    examples = _discussion_examples(s["task_concept"], terms)
    if examples:
        # Once the example has been offered, don't go back to oral arithmetic.
        if any(prefix + example in recent for example in examples):
            examples = examples[1:]
        for example in examples:
            if prefix + example not in recent:
                return prefix + example
    if any(reply.startswith(prefix) for reply in recent):
        return prefix + "Можешь прислать начало своей программы и отметить, на какой строке возник вопрос?"
    return prefix + "Какое действие хочешь потренировать и что в нём пока вызывает вопросы?"


class Review(MentorState, total=False):
    incoming_code: str
    message: str
    clarifying: bool
    refusal: str
    previous_concept: str
    previous_code: str
    previous_question: str
    previous_hints: int
    assessment: dict


class Help(MentorState, total=False):
    requested: bool
    refusal: str
    assessment: dict


class Execution(TypedDict, total=False):
    code: str
    stdin: str
    tests: list[dict]
    execution: dict
    refusal: str
    output: str


def _linear(schema, **steps):
    graph = StateGraph(schema)
    previous = START
    for name, step in steps.items():
        graph.add_node(name, step)
        graph.add_edge(previous, name)
        previous = name
    graph.add_edge(previous, END)
    return graph.compile(checkpointer=False)


def _gate(graph, source, target):
    graph.add_conditional_edges(source, lambda s: END if s.get("refusal") else target, [END, target])


def _intake(s: Review):
    code = s["incoming_code"]
    previous = s.get("code", "")
    if s["clarifying"]:
        context = merge_fields(
            {"extra_context": s.get("student_clarifications", "")}, {"extra_context": s["message"]}
        ).get("extra_context", "")
        return {
            "code": code or previous,
            "student_clarifications": context,
            "extra_context": context,
            "execution": {} if code and code != previous else s.get("execution", {}),
        }
    if not code.strip():
        return {"refusal": "Пришли свою попытку, и я проверю её."}
    if not s.get("problem"):
        return {"refusal": "Код получил. Пришли условие задачи — какой результат нужен?"}
    if previous.strip() == code.strip():
        return {"refusal": "Эту версию уже проверили. Что в предыдущем ответе разобрать подробнее?"}
    return {
        "code": code,
        "question": s["message"] if s["message"] != s["problem"] else "",
        "attempt": s.get("attempt", 1) + int(bool(previous)),
        "execution": {},
        "extra_context": s.get("student_clarifications", ""),
        "knowledge_hypothesis": {},
        "hypothesis_version": "",
        "hint_text": "",
        "hint_review": {},
    }


def _review(steps, assess_attempt):
    graph = StateGraph(Review)
    graph.add_node("intake", _intake)
    graph.add_node("analyze_solution", steps["analyze_solution"], input_schema=Review)
    graph.add_node("fix_hypothesis", steps["fix_hypothesis"], input_schema=Review)
    for name in (
        "load_profile",
        "enough_data",
        "need_run",
        "isolated_run",
        "analyze_error",
        "enrich_context",
    ):
        graph.add_node(name, steps[name])
    graph.add_node("save_audit", lambda s: {"audit_reason": "container_error"})
    graph.add_node("assess_attempt", assess_attempt)
    graph.add_edge(START, "intake")
    _gate(graph, "intake", "load_profile")
    graph.add_edge("load_profile", "analyze_solution")
    graph.add_edge("analyze_solution", "enough_data")
    graph.add_conditional_edges(
        "enough_data", lambda s: "need_run" if s["enough"] else END, ["need_run", END]
    )
    graph.add_conditional_edges("need_run", steps["route_run"], ["isolated_run", "fix_hypothesis"])
    graph.add_conditional_edges(
        "isolated_run",
        steps["route_run_outcome"],
        {"crashed": "analyze_error", "execution_result": "analyze_solution"},
    )
    graph.add_conditional_edges(
        "analyze_error",
        steps["route_error"],
        {"container_error": "save_audit", "logic_error": "enrich_context"},
    )
    graph.add_edge("enrich_context", "analyze_solution")
    graph.add_edge("save_audit", END)
    graph.add_edge("fix_hypothesis", "assess_attempt")
    graph.add_edge("assess_attempt", END)
    return graph.compile(checkpointer=False)


def _help(steps, load_profile, assess_attempt, *, solution):
    def gate(s: Help):
        if not s.get("requested"):
            return {"refusal": "Хочешь обсудить предыдущий ответ подробнее?"}
        if s.get("current_issue") == "no_issue":
            return {"refusal": "Последняя попытка верна. Что в ней разобрать подробнее?"}
        if not s.get("knowledge_hypothesis") or not s.get("enough") or s.get("final_status"):
            if s.get("missing_question"):
                return {"refusal": s["missing_question"]}
            return {"refusal": "Сначала пришли свою попытку решения задачи."}
        if solution and s["hints_given"] < MAX_HINTS:
            return {"refusal": EARLY_SOLUTION}
        if not solution and s["hints_given"] >= MAX_HINTS:
            return {"refusal": "Можем обсудить подсказки или перейти к полному разбору."}
        return {}

    graph = StateGraph(Help)
    check, first, last = (
        ("solution_gate", "full_solution", "finishes")
        if solution
        else ("hint_gate", "current_hint", "check_hint_leak")
    )
    graph.add_node(check, gate)
    graph.add_node("load_profile", load_profile)
    graph.add_node(first, steps[first], input_schema=Help)
    if solution:
        graph.add_node("assess_attempt", assess_attempt)
        graph.add_edge("load_profile", "assess_attempt")
        graph.add_edge("assess_attempt", first)
        graph.add_node(last, lambda s: {"final_status": "finished"})
    else:
        graph.add_edge("load_profile", first)
        graph.add_node(last, steps[last])
    graph.add_edge(START, check)
    _gate(graph, check, "load_profile")
    graph.add_edge(first, last)
    graph.add_edge(last, END)
    return graph.compile(checkpointer=False)


def _execution(steps):
    def validate_input(s: Execution):
        if not s["code"].strip():
            return {"refusal": "Пришли программу, которую нужно запустить."}
        return {"tests": [{"input": s["stdin"]}]}

    def format_output(s: Execution):
        run = s["execution"]
        if run["status"] == "container_error":
            return {"output": "Не удалось запустить программу: изолированная среда недоступна."}
        case = run["cases"][0] if run.get("cases") else run
        out, err = case.get("stdout", ""), case.get("stderr", "")
        if run["status"] != "success" and not err:
            err = run.get("error") or "Ошибка выполнения программы."
        return {"output": out + err or "Программа ничего не вывела."}

    graph = StateGraph(Execution)
    graph.add_node("validate_input", validate_input)
    graph.add_node("isolated_run", steps["isolated_run"])
    graph.add_node("format_output", format_output)
    graph.add_edge(START, "validate_input")
    _gate(graph, "validate_input", "isolated_run")
    graph.add_edge("isolated_run", "format_output")
    graph.add_edge("format_output", END)
    return graph.compile(checkpointer=False)


class Subflows:
    def __init__(self, llm, profiles, runner, task_provider):
        self.llm = llm
        self.profiles = profiles
        self.tasks = task_provider or UnconfiguredLeetCodeTaskProvider()
        self.steps = bind_steps(llm, profiles, runner, self.tasks)
        self.graphs = {
            "get_user_profile": _linear(
                ProfileQuery, read_profile=self.read_profile, summarize_evidence=self.summarize_evidence
            ),
            "grade_user_topic": _linear(
                Answer,
                load_profile=self.load_profile,
                collect_answer=self.collect_answer,
                assess_answer=self.assess_answer,
            ),
            "pick_task": self._practice(),
            "review_code": _review(self.steps, self.assess_attempt),
            "get_hint": _help(self.steps, self.load_profile, self.assess_attempt, solution=False),
            "get_solution": _help(self.steps, self.load_profile, self.assess_attempt, solution=True),
            "run_code": _execution(self.steps),
        }

    def invoke(self, name, data):
        return Context().run(self.graphs[name].invoke, data, config=subflow_config(name))

    def read_profile(self, s: ProfileQuery):
        return {"stored": self.profiles.read(s["student_id"])}

    def summarize_evidence(self, s: ProfileQuery):
        profile = s["stored"]
        return {
            "result": {
                "observations": profile["possible_difficulties"],
                "progress": profile["learning_progress"],
                "recent": [
                    {
                        "type": e["type"],
                        "concept": e["concept"],
                        **{
                            key: e["payload"][key]
                            for key in (
                                "source",
                                "grade",
                                "observation",
                                "reported_difficulty",
                                "corrected_concept",
                                "correction",
                                "applied_concept",
                                "application",
                                "hint_level",
                            )
                            if key in e["payload"]
                        },
                    }
                    for e in profile["events"][-12:]
                    if e["concept"]
                ],
                "note": (
                    profile["note"]
                    + " Вспоминай только зафиксированные детали. Не восстанавливай исходные числа, "
                    "строки кода или вывод по смыслу наблюдений. Если приводишь новый пример, "
                    "явно назови его примером."
                ),
            }
        }

    def load_profile(self, s):
        return {"profile": self.profiles.read(s["student_id"])}

    def collect_answer(self, s: Answer):
        return {
            "evidence": {
                "topic": s["topic"],
                "history": s["history"][-4:],
                "student": s["text"],
                "active_concept": s["active_concept"],
                "progress": s["profile"]["learning_progress"],
            }
        }

    def assess_answer(self, s: Answer):
        return {"result": self.llm.assess_answer(s["evidence"]).model_dump()}

    def assess_attempt(self, s):
        grade = self.llm.assess_attempt(
            {
                "problem": s["problem"],
                "code": s["code"],
                "question": s.get("student_message", s.get("question", "")),
                "diagnosis": s["diagnosis"],
                "clarifications": s.get("student_clarifications", ""),
                "previous_concept": s.get("previous_concept", ""),
                "previous_code": s.get("previous_code", ""),
                **revision_context(s),
                "history": s.get("tutoring_history", []),
                "hints_received": s.get("previous_hints", s["hints_given"]),
                "progress": s["profile"]["learning_progress"],
            }
        ).model_dump()
        proposal = grade.pop("proposed_fix_quote", "").strip()
        if "incoming_code" not in s:
            return {"assessment": grade}
        if s["current_issue"] == "syntax_error" and (observation := syntax_observation(s["code"])):
            grade["observation"] = observation
            if grade["result"] == "correct":
                grade["result"] = "incorrect"
        correct = grade["result"] == "correct" or s["current_issue"] == "no_issue"
        concept = s.get("previous_concept") if correct else s["diagnosis"].get("concept")
        grade["concept"] = concept or grade["concept"]
        if correct:
            grade["result"] = "correct"
            if s.get("previous_concept") == "python_syntax":
                grade["observation"] = (
                    syntax_correction(s["previous_code"], s["code"]) or grade["observation"]
                )
            return {
                "assessment": grade,
                "diagnosis": {**s["diagnosis"], "concept": grade["concept"], "issue_key": "no_issue"},
                "current_issue": "no_issue",
                "hints_given": 0,
                "hint_level": 0,
            }
        if (
            s["clarifying"]
            and not s["incoming_code"]
            and proposal
            and proposal in s["student_message"]
            and grade["result"] in {"incorrect", "partial"}
        ):
            grade.update(result="partial", proposed_fix=True)
        return {"assessment": grade}

    def _practice(self):
        graph = StateGraph(TaskSelection)
        graph.add_node("practice_profile", self.steps["practice_profile"])
        graph.add_node("select_candidate", self.select_candidate)
        graph.add_node("compose_assignment", self.compose_assignment)
        graph.add_edge(START, "practice_profile")
        graph.add_edge("practice_profile", "select_candidate")
        _gate(graph, "select_candidate", "compose_assignment")
        graph.add_edge("compose_assignment", END)
        return graph.compile(checkpointer=False)

    def select_candidate(self, s: TaskSelection):
        # A new chat has no active statement. Preserve the order of demonstrated
        # work; the aggregated progress map has no notion of the latest program.
        programs = [
            event["payload"]["observation"] for event in s["profile"].get("events", [])
            if event["payload"].get("source") == "review_code"
            and event["payload"].get("grade") == "correct" and event["payload"].get("observation")
        ]

        def rank(candidates):
            available = [slug for slug in candidates if slug != s["previous_id"]]
            if not available:
                return []
            data = {
                "choices": available,
                "topic": s["task_concept"],
                "keyword": s.get("keyword", ""),
                "request": s["request"],
                "recent": s["recent"],
                "previous": s["previous_task"],
                "recent_correct_programs": programs[-3:],
                "observations": s["profile"]["llm_analysis"].get("recommended_focus", []),
                "progress": s["profile"].get("learning_progress", {}),
            }
            if isinstance(candidates, dict):
                data["statements"] = {key: candidates[key] for key in available}
            return [slug for slug in self.llm.rank_tasks(data).task_ids if slug in available]

        try:
            options = {}
            if isinstance(self.tasks, MCPLeetCodeTaskProvider):
                options = {"rank": rank, "keyword": s.get("keyword", ""), "verify": rank}
            task = self.tasks.select_task(concept=s["task_concept"], profile=s["profile"], **options)
        except ValueError as exc:
            if isinstance(self.tasks, MCPLeetCodeTaskProvider) and not isinstance(exc, NoMatchingTask):
                raise RuntimeError("Не удалось проверить ответ при подборе задачи.") from exc
            return {"refusal": _no_match(s)}
        if not task.problem.strip():
            return {"refusal": "Не получил условие задачи. Попробуем другую тему?"}
        return {"selected": task, "task_id": task.task_id}

    def compose_assignment(self, s: TaskSelection):
        return self.steps["compose_assignment"](s, s["selected"])

    def exercise(self, s, name, args, requested):
        lesson = s.get("lesson", {})
        different_task = (
            name == "review_code" and args.get("different_task") and args["problem"] != lesson.get("problem")
        )
        fresh = name == "pick_task" or different_task or not lesson or s.get("stage") == "finished"
        if fresh:
            key = json.dumps([s["session_id"], s["turn_id"]])
            data = {
                "session_id": "mentor:task:" + uuid5(NAMESPACE_URL, key).hex,
                "student_id": s["student_id"],
                "attempt": 1,
                "hints_given": 0,
            }
        else:
            data = dict(lesson)

        if name == "pick_task":
            data.update(
                task_concept=args["topic"],
                keyword=args.get("keyword", ""),
                request=s["text"],
                recent=s.get("history", [])[-2:],
                previous_task=lesson.get("problem", ""),
                previous_id=lesson.get("task_id", ""),
            )
        elif name == "review_code":
            # A full solution ends the attempt. A new program for the same
            # exercise can still refer to its statement without repeating it.
            statement = data.get("problem") or args["problem"]
            if not statement and not different_task:
                statement = lesson.get("problem", "")
            data.update(
                problem=statement,
                incoming_code=s["code"] or s.get("pending_code", ""),
                message=s["text"],
                student_message="\n\n".join(filter(None, (s["problem"], s["text"]))),
                clarifying=not fresh and s.get("stage") == "clarification",
                previous_code=data.get("code", ""),
                previous_question=data.get("question", ""),
                previous_hints=data["hints_given"],
                previous_concept=(
                    data.get("diagnosis", {}).get("concept", "")
                    if data.get("current_issue") not in (None, "", "no_issue")
                    else ""
                ),
                tutoring_history=s.get("history", [])[-4:],
            )
        else:
            data.update(requested=requested, tutoring_history=s.get("history", [])[-4:])
            if name == "get_hint":
                data["hint_request"] = {
                    "message": s["text"],
                    "restrictions": s["classification"]["restrictions"],
                }
        result = self.invoke(name, data)
        if result.get("refusal"):
            if name in {"get_hint", "get_solution"}:
                return {"refusal": result["refusal"]}
            updates = {"published": result["refusal"]}
            if name == "review_code" and not data["problem"] and data["incoming_code"]:
                updates["pending_code"] = data["incoming_code"]
            return updates

        stage, reply, evidence = "student_action", "", {}
        concept = result.get("diagnosis", {}).get("concept", "")
        issue = result.get("current_issue", "")
        if name == "pick_task":
            stage, reply = "solve_generated_task", result["problem"]
        elif name == "review_code":
            if result.get("error_origin") == "container":
                stage, reply = "finished", "Не удалось выполнить проверку в изолированной среде."
                evidence = {"type": "container_error", "concept": ""}
            elif not result["enough"]:
                stage, reply = "clarification", result["missing_question"]
                revision = result["diagnosis"].get("revision")
                if (
                    revision
                    and revision["before"].strip()
                    and revision["before"] in data["previous_code"]
                    and revision["after"].strip()
                    and revision["after"] in result["code"]
                    and revision["before"] != revision["after"]
                    and revision["observation"].strip()
                ):
                    evidence = {
                        "type": "ungraded_revision",
                        "concept": concept,
                        "observation": revision["observation"],
                        "grade": "insufficient",
                    }
            else:
                grade = result["assessment"]
                if grade["result"] != "insufficient":
                    kind = "suspected_gap"
                    if grade["result"] == "correct":
                        kind = (
                            "corrected_attempt" if data["previous_concept"] else "demonstrated_understanding"
                        )
                    elif grade.get("proposed_fix"):
                        kind = "partial_understanding"
                    evidence = {
                        "type": kind,
                        "concept": grade["concept"],
                        "issue": issue,
                        "observation": grade["observation"],
                        "grade": grade["result"],
                    }
                    reported = grade["reported_difficulty"]
                    previous = data["previous_concept"]
                    correction = grade["previous_correction"].strip()
                    if (
                        reported
                        and reported["quote"].strip()
                        and reported["quote"] in data["student_message"]
                        and reported["observation"].strip()
                        and (
                            not correction
                            or reported["concept"] == grade["concept"]
                            and any(char.isalpha() for char in reported["quote"])
                        )
                    ):
                        evidence["reported_difficulty"] = reported["observation"]
                        if kind == "suspected_gap" and reported["kind"] == "misconception":
                            evidence["type"] = "reported_misconception"
                    if (
                        correction
                        and previous
                        and previous != grade["concept"]
                        and data["previous_code"] != result["code"]
                        and grade["result"] != "correct"
                    ):
                        evidence.update(corrected_concept=previous, correction=correction)
                    skill = grade["applied_skill"]
                    if skill and grade["result"] == "correct":
                        prior = result["profile"]["learning_progress"].get(skill["concept"])
                        if (
                            prior
                            and prior["type"] == "self_report"
                            and skill["concept"] != grade["concept"]
                            and skill["code_quote"].strip()
                            and skill["code_quote"] in result["code"]
                            and skill["observation"].strip()
                        ):
                            evidence.update(
                                applied_concept=skill["concept"], application=skill["observation"]
                            )
                if result["hints_given"] >= MAX_HINTS:
                    stage = "full_solution"
        elif name == "get_solution":
            stage, reply = "finished", result["full_solution_text"]
            grade = result["assessment"]
            evidence = {
                "type": "solution_received",
                "concept": concept,
                "issue": issue,
                "grade": grade["result"],
                "observation": grade["observation"],
                "used_full_solution": True,
            }
        else:
            reply = result["hint_text"]
            evidence = {
                "type": "hint_received",
                "concept": concept,
                "issue": issue,
                "hint_level": result["hints_given"],
            }
        ids = s.get("workflow_ids", [])
        saved = {
            k: v for k, v in result.items()
            if k in MentorState.__annotations__ and k not in {"hint_candidate", "hint_request"}
        }
        if name == "review_code":
            saved["confirmed_correction"] = evidence.get("correction", "")
        return {
            "lesson": saved,
            "workflow_ids": [*ids, result["session_id"]] if fresh else ids,
            "task": result["problem"],
            "submission": result.get("code", ""),
            "stage": stage,
            "hints": result.get("hints_given", 0),
            "pending_code": "",
            "published": reply,
            "pending_evidence": evidence,
        }
