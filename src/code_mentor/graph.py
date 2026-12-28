"""Exact blocks and arrows from docs/Student_Code_Review_original.pdf.

No additional conceptual decision steps have been inserted. Where the drawing
names a user action, LangGraph interrupt waits for real user input.
"""
from __future__ import annotations

from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

from .errors import InputError
from .llm import DiagnosisOutput, MentorLLM
from .profile import StudentProfileStore
from .rules import (MAX_HINTS, code_hash, initial_missing, merge_fields,
                    need_execution, safe_fallback, syntax_error)
from .sandbox import DisabledSandbox, Sandbox
from .state import MentorState
from .tasks import TaskProvider, UnconfiguredLeetCodeTaskProvider
from .tutoring import resolve_message, reviewed_text


BLOCK_LABELS = {
    "start_question": "Вопрос студенту: Студент хочет пообщаться о задаче или пройти обучение на уже известную ему нехватку знаний в конкретной теме?",
    "practice_profile": "Загрузка профиля знаний студента",
    "student_input": "Условие, код и вопрос студента",
    "load_profile": "Загрузка профиля знаний студента",
    "analyze_solution": "Анализ решения и результата запуска кода",
    "enough_data": "Достаточно данных?",
    "clarify_student": "Уточнение у студента",
    "need_run": "Нужен запуск кода?",
    "isolated_run": "Изолированный запуск",
    "crashed": "Упал с ошибкой",
    "execution_result": "Результат запуска",
    "analyze_error": "Анализ ошибки",
    "logic_error": "Ошибка в логике",
    "container_error": "Ошибка с контейнером",
    "enrich_context": "Обогатить контекст",
    "save_audit": "Сохранить ошибку для аудита",
    "error_exit": "Выход с ошибкой",
    "fix_hypothesis": "Фиксация гипотезы ошибки",
    "current_hint": "Подсказка текущего уровня",
    "check_hint_leak": "Проверка подсказок на утечку",
    "full_solution": "Полное решение и объяснение всех ошибок",
    "student_actions": "Действия студента + Обновление базы знаний студента",
    "new_attempt": "Новая попытка",
    "requests_hint": "Просит подсказку",
    "finishes": "Завершает",
    "wants_free_dialogue": "Хочет свободный диалог о знаниях и обучении",
    "knowledge_dialogue": "Диалог о знаниях и пробелах",
    "wants_extra": "Хочет дополнительное задание?",
    "extra_assignment": "Дополнительное задание на пробелы в знаниях",
    "generate_assignment": "Создание условия задачи для студента (mcp leetcode)",
}

EDGE_SPEC = [
    ("START", "start_question", ""),
    ("start_question", "student_input", "Получаем кейс с задачей от студента"),
    ("start_question", "practice_profile", "От студента получаем тему, в которой он хочет тренироваться и обучаться"),
    ("practice_profile", "generate_assignment", ""),
    ("student_input", "load_profile", ""),
    ("load_profile", "analyze_solution", ""),
    ("analyze_solution", "enough_data", ""),
    ("enough_data", "need_run", "Да"),
    ("enough_data", "clarify_student", "Нет"),
    ("clarify_student", "enough_data", ""),
    ("need_run", "isolated_run", "Да"),
    ("need_run", "fix_hypothesis", "Нет"),
    ("isolated_run", "crashed", "Упал с ошибкой"),
    ("isolated_run", "execution_result", "Результат запуска"),
    ("crashed", "analyze_error", ""),
    ("analyze_error", "logic_error", "Ошибка в логике"),
    ("analyze_error", "container_error", "Ошибка с контейнером"),
    ("logic_error", "enrich_context", ""),
    ("enrich_context", "enough_data", ""),
    ("container_error", "save_audit", ""),
    ("save_audit", "error_exit", ""),
    ("error_exit", "END", ""),
    ("execution_result", "analyze_solution", ""),
    ("fix_hypothesis", "current_hint", "До 3 раз"),
    ("fix_hypothesis", "full_solution", "Больше 3 раз"),
    ("current_hint", "check_hint_leak", ""),
    ("check_hint_leak", "student_actions", ""),
    ("student_actions", "new_attempt", "Новая попытка"),
    ("student_actions", "requests_hint", "Просит подсказку"),
    ("student_actions", "finishes", "Завершает"),
    ("requests_hint", "fix_hypothesis", ""),
    ("new_attempt", "load_profile", ""),
    ("full_solution", "finishes", ""),
    ("finishes", "wants_free_dialogue", ""),
    ("wants_free_dialogue", "knowledge_dialogue", "Да"),
    ("wants_free_dialogue", "wants_extra", "Нет"),
    ("knowledge_dialogue", "wants_extra", ""),
    ("wants_extra", "extra_assignment", "Да"),
    ("wants_extra", "END", "Нет"),
    ("extra_assignment", "generate_assignment", ""),
    ("generate_assignment", "student_input", "Ожидаем решения задачи от студента"),
]



def revision_context(s):
    if s.get("clarifying") or not s.get("previous_question") or not s.get("previous_code"):
        return {}
    return {"previous_question": s["previous_question"], "previous_code": s["previous_code"]}


def _diagnosis_context(s: MentorState) -> dict[str, Any]:
    return {
        "problem": s.get("problem", ""),
        "code": s.get("code", ""),
        "question": s.get("question", ""),
        "profile": s.get("profile", {}),
        "execution": s.get("execution", {}),
        "extra_context": s.get("extra_context", ""),
    }


def bind_steps(llm: MentorLLM, profiles: StudentProfileStore,
               sandbox: Sandbox | None = None, task_provider: TaskProvider | None = None):
    runner = sandbox or DisabledSandbox()
    tasks = task_provider or UnconfiguredLeetCodeTaskProvider()

    def start_question(s: MentorState) -> dict[str, Any]:
        """Вопрос студенту на схеме. Python маршрутизирует выбор, LLM не нужен."""
        choice = s.get("entry_mode")
        topic = s.get("task_concept", "")
        if choice not in {"own", "practice"} or (choice == "practice" and not topic.strip()):
            answer = interrupt({
                "type": "start_choice",
                "question": "У тебя уже есть задача и код или хочешь потренироваться по теме?",
                "choices": ["own", "practice"],
                "expected_fields": {"own": ["problem", "code", "question"], "practice": ["topic"]},
            })
            if not isinstance(answer, dict) or answer.get("mode") not in {"own", "practice"}:
                raise InputError("Ожидается {'mode': 'own'|'practice', ...}")
            choice = answer["mode"]
            topic = str(answer.get("topic", topic)).strip()
            if choice == "practice" and not topic:
                raise InputError("Для тренировки нужна конкретная тема ('topic').")
            submission = merge_fields(s, answer)
        else:
            submission = {}
        return {"entry_mode": choice, "task_concept": topic, **submission,
                "case_received": bool(submission.get("problem") or submission.get("code") or
                                      s.get("problem") or s.get("code"))}

    def route_start(s: MentorState) -> Literal["student_input", "practice_profile"]:
        return "practice_profile" if s.get("entry_mode") == "practice" else "student_input"

    def _read_and_analyze_profile(s: MentorState) -> dict[str, Any]:
        """Inside the existing load box: Python reads SQLite; LLM interprets.

        No new graph node. LLM assessment is ephemeral and is NOT written back
        to the profile database as a proven student skill/knowledge deficit.
        """
        stored = profiles.read(s.get("student_id", "anonymous"))
        assessment = llm.analyze_profile({
            "events": stored.get("events", []),
            "recent_chat": stored.get("recent_chat", []),
            "possible_difficulties": stored.get("possible_difficulties", {}),
            "learning_progress": stored.get("learning_progress", {}),
            "recorded_observations_note": stored.get("note", ""),
            "requested_topic": s.get("task_concept", ""),
        })
        return {"profile": {**stored, "llm_analysis": assessment.model_dump()}}

    def practice_profile(s: MentorState) -> dict[str, Any]:
        """Right-side original «Загрузка профиля знаний студента»: Python + LLM."""
        return _read_and_analyze_profile(s)

    def wait_for_student(s: MentorState, prompt: dict) -> tuple[Any, dict]:
        start = s.get("tutoring_turn", 0)
        history = list(s.get("tutoring_history", []))
        updates = {"hint_request": {}}
        reply = prompt.get("message") or prompt.get("hint", "")
        response = interrupt(prompt)
        cached = None
        index = 0
        while isinstance(response, dict) and response.get("action") == "message":
            text = response.get("text", "")
            code = response.get("code", "")
            if not isinstance(text, str) or not isinstance(code, str):
                raise InputError("Ожидался текст сообщения или код.")
            if code.strip():
                fields = {"action": "new_attempt", "code": code}
                if text.strip():
                    fields["problem" if not s.get("problem") else "question"] = text.strip()
                return fields, updates
            if not text.strip() or len(text) > 20000:
                raise InputError("Отправь непустое сообщение до 20 000 символов.")
            student, session = s["student_id"], s["session_id"]
            if cached is None:
                cached = profiles.tutoring_turns(student, session, start)
            if index < len(cached):
                turn = cached[index]
                if turn["message"] != text:
                    raise InputError("История сообщений изменилась. Открой чат заново.")
            else:
                choice, turn = resolve_message(llm, s, prompt, history, reply, text)
                if choice is not None:
                    updates["hint_request"] = choice.pop("hint_request", {})
                    return choice, {**updates, "student_intent": turn["intent"], "student_message": text}
                profiles.save_tutoring_turn(student, session, start + index, turn)
            reply = turn["answer"]
            if turn["intent"] != "unknown":
                history = [*history[-5:], {key: value for key, value in turn.items() if key != "fallback_reason"}]
            index += 1
            updates = {"tutoring_turn": start + index, "tutoring_history": history, "hint_request": {},
                       "student_message": "" if turn["intent"] == "unknown" else text, "student_intent": turn["intent"],
                       "confusion_topic": turn["confusion_topic"], "understanding_status": "unverified"}
            response = interrupt({"type": "tutoring_reply", "message": reply, "stage": prompt["type"]})
        return response, updates

    def student_input(s: MentorState) -> dict[str, Any]:
        """Ввод кейса; после генерации задачи обязательно ждём код от студента."""
        if s.get("awaiting_generated_task"):
            answer, updates = wait_for_student(s, {"type": "solve_generated_task",
                "problem": s.get("problem", ""),
                "message": "С чего хочешь начать? Можем разобрать условие, обсудить идею или проверить твой код.",
                "expected_fields": ["code", "question"]})
            if not isinstance(answer, dict):
                raise InputError("Ожидается {'code': '...', 'question': '...'}")
            fields = merge_fields(s, answer)
            return {**updates, **fields, "awaiting_generated_task": False, "case_received": True,
                    "execution": {}, "diagnosis": {}, "analysis_diagnosis": {},
                    "extra_context": "", "hints_given": 0,
                    "current_issue": "", "attempt": 1, "context_changed": False}
        if s.get("case_received"):
            return {"attempt": s.get("attempt", 1), "hints_given": s.get("hints_given", 0),
                    "events": s.get("events", [])}
        answer, updates = wait_for_student(s, {"type": "student_case",
            "message": "Отправь условие задачи, свою попытку решения и вопрос.",
            "expected_fields": ["problem", "code", "question", "tests"]})
        if not isinstance(answer, dict):
            raise InputError("Ожидается словарь с условиями/кодом/вопросом")
        return {**updates, **merge_fields(s, answer), "case_received": True,
                "attempt": 1, "hints_given": 0, "events": s.get("events", [])}

    def load_profile(s: MentorState) -> dict[str, Any]:
        """Central original «Загрузка профиля знаний студента»: Python + LLM."""
        return _read_and_analyze_profile(s)

    def analyze_solution(s: MentorState) -> dict[str, Any]:
        missing = initial_missing(s.get("problem", ""), s.get("code", ""))
        if missing:
            return {"diagnosis": DiagnosisOutput(
                data_sufficient=False, clarification_question=missing,
                needs_execution=False, hypothesis="", issue_key="", concept="", evidence="").model_dump(),
                "context_changed": False}
        syn = syntax_error(s.get("code", ""))
        if syn:
            diag = DiagnosisOutput(data_sufficient=True, clarification_question="", needs_execution=False,
                hypothesis=f"Ошибка синтаксиса: {syn}", issue_key="syntax_error", concept="python_syntax",
                evidence="ast.parse обнаружил SyntaxError; программа не выполнялась.")
        else:
            payload = {**revision_context(s), **_diagnosis_context(s)}
            if s.get("clarifying") and s.get("previous_code") and s.get("previous_code") != s.get("code"):
                payload["previous_code"] = s.get("previous_code")
            diag = llm.diagnose(payload)
        return {"diagnosis": diag.model_dump(), "context_changed": False}

    def enough_data(s: MentorState) -> dict[str, Any]:
        diag = s.get("diagnosis", {})
        missing = initial_missing(s.get("problem", ""), s.get("code", ""))
        if not missing and s.get("context_changed"):
            syn = syntax_error(s.get("code", ""))
            if syn:
                diag = DiagnosisOutput(data_sufficient=True, clarification_question="", needs_execution=False,
                    hypothesis=f"Ошибка синтаксиса: {syn}", issue_key="syntax_error", concept="python_syntax",
                    evidence="AST-проверка").model_dump()
            else:
                diag = llm.diagnose(_diagnosis_context(s)).model_dump()
        question = missing
        if not question and not diag.get("data_sufficient"):
            question = diag.get("clarification_question") or "Уточни ожидаемое и фактическое поведение программы."
        return {"diagnosis": diag, "analysis_diagnosis": diag, "enough": not bool(question),
                "missing_question": question, "context_changed": False}

    def route_enough(s: MentorState) -> Literal["need_run", "clarify_student"]:
        return "need_run" if s.get("enough", False) else "clarify_student"

    def clarify_student(s: MentorState) -> dict[str, Any]:
        """Human input; LangGraph pauses and resumes this SAME node."""
        response, updates = wait_for_student(s, {"type": "clarification", "message": s.get("missing_question") or "Уточни данные задачи.",
                              "accepted_fields": ["problem", "code", "question", "tests", "extra_context"]})
        if not isinstance(response, dict):
            response = {"extra_context": str(response)}
        fields = merge_fields(s, response)
        if "extra_context" in fields:
            fields["student_clarifications"] = merge_fields(
                {"extra_context": s.get("student_clarifications", "")},
                {"extra_context": response["extra_context"]},
            )["extra_context"]
        return {**updates, **fields, "context_changed": True}

    def need_run(s: MentorState) -> dict[str, Any]:
        return {"run_required": need_execution(s)}

    def route_run(s: MentorState) -> Literal["isolated_run", "fix_hypothesis"]:
        return "isolated_run" if s.get("run_required", False) else "fix_hypothesis"

    def isolated_run(s: MentorState) -> dict[str, Any]:
        result = runner.run(s.get("code", ""), s.get("tests", []))
        result = {**result, "code_hash": code_hash(s.get("code", ""))}
        return {"execution": result,
                "run_outcome": "success" if result.get("status") == "success" else "crashed"}

    def route_run_outcome(s: MentorState) -> Literal["crashed", "execution_result"]:
        return "crashed" if s.get("run_outcome") == "crashed" else "execution_result"

    def crashed(s: MentorState) -> dict[str, Any]:
        return {}

    def execution_result(s: MentorState) -> dict[str, Any]:
        return {}

    def analyze_error(s: MentorState) -> dict[str, Any]:
        e = s.get("execution", {})
        if e.get("status") == "container_error":
            return {"error_origin": "container", "analysis_error_text": str(e.get("error", ""))}
        note = llm.interpret_runtime_error({"problem": s.get("problem", ""),
                "code": s.get("code", ""), "execution": e})
        return {"error_origin": "logic", "analysis_error_text": note.note}

    def route_error(s: MentorState) -> Literal["logic_error", "container_error"]:
        return "container_error" if s.get("error_origin") == "container" else "logic_error"

    def logic_error(s: MentorState) -> dict[str, Any]:
        return {}

    def container_error(s: MentorState) -> dict[str, Any]:
        return {}

    def enrich_context(s: MentorState) -> dict[str, Any]:
        err = s.get("analysis_error_text", "")
        new = (s.get("extra_context", "") + "\n" + "Ошибка выполнения: " + err).strip()[:10_000]
        return {"extra_context": new, "context_changed": True}

    def save_audit(s: MentorState) -> dict[str, Any]:
        # Both the audit event and audit_reason are visible to the student.
        # Docker stderr can include host paths and daemon configuration.
        error = "Не удалось выполнить проверку в изолированной среде."
        profiles.record(event_id=f"{s.get('session_id','')}:container:{s.get('attempt',1)}",
                        student_id=s.get("student_id", "anonymous"),
                        session_id=s.get("session_id", ""), event_type="container_error",
                        payload={"description": error})
        return {"audit_reason": error}

    def error_exit(s: MentorState) -> dict[str, Any]:
        return {"final_status": "error_exit"}

    def fix_hypothesis(s: MentorState) -> dict[str, Any]:
        """LLM формирует гипотезу; Python запоминает её и считает подсказки.

        На повторном запросе подсказки для ТОЙ ЖЕ версии кода и диагноза
        не тратим повторный LLM-вызов. Гипотеза не равна доказанному пробелу.
        """
        diag = dict(s.get("diagnosis", {}))
        version_key = code_hash(s.get("code", "") + "\n" + str(s.get("attempt", 1))
                                + "\n" + str(diag.get("issue_key", ""))
                                + "\n" + str(diag.get("evidence", "")))
        if s.get("hypothesis_version") == version_key and s.get("knowledge_hypothesis"):
            hyp = dict(s["knowledge_hypothesis"])
        else:
            result = llm.form_hypothesis({
                **revision_context(s),
                "problem": s.get("problem", ""), "student_code": s.get("code", ""),
                "question": s.get("question", ""), "diagnosis": diag,
                "execution": s.get("execution", {}),
                "profile": s.get("profile", {}),
                "extra_context": s.get("extra_context", ""),
            })
            hyp = result.model_dump()
        if diag.get("issue_key") == "syntax_error":
            hyp.update(issue_key=diag["issue_key"], concept=diag["concept"])
        issue = hyp.get("issue_key") or diag.get("issue_key") or "unknown"
        updated_diag = {**diag, "hypothesis": hyp.get("technical_cause", ""),
                        "issue_key": issue,
                        "concept": hyp.get("concept") or diag.get("concept", "")}
        if issue != s.get("current_issue", ""):
            counter = 0
        else:
            counter = s.get("hints_given", 0)
        return {"diagnosis": updated_diag, "knowledge_hypothesis": hyp,
                "hypothesis_version": version_key, "current_issue": issue,
                "hints_given": counter, "hint_level": min(MAX_HINTS, counter + 1)}

    def route_hint_budget(s: MentorState) -> Literal["current_hint", "full_solution"]:
        return "current_hint" if s.get("hints_given", 0) < MAX_HINTS else "full_solution"

    def current_hint(s: MentorState) -> dict[str, Any]:
        level = min(MAX_HINTS, s.get("hints_given", 0) + 1)
        reply = llm.hint({"level": level, "problem": s.get("problem", ""),
            "hint_request": s.get("hint_request", {}),
            "student_code": s.get("code", ""), "diagnosis": s.get("diagnosis", {}),
            "confirmed_correction": s.get("confirmed_correction", ""),
            "student_clarifications": s.get("student_clarifications", ""),
            "tutoring_history": s.get("tutoring_history", []),
            "knowledge_hypothesis": s.get("knowledge_hypothesis", {}),
            "previous_hints": [x.get("hint", "") for x in s.get("events", []) if x.get("kind") == "hint"],
            "profile": s.get("profile", {})})
        return {"hint_candidate": reply.hint, "hints_given": level, "hint_level": level}

    def check_hint_leak(s: MentorState) -> dict[str, Any]:
        """Existing diagram node, now guarded by LLM-as-a-Judge.

        An unapproved candidate must NEVER become the user-visible hint.
        One internal rewrite is allowed; the node still has the same outgoing
        edge to student_actions, so the author's workflow remains unchanged.
        """
        level = max(1, min(MAX_HINTS, s.get("hint_level", 1)))
        candidate = str(s.get("hint_candidate", "") or "").strip()
        base = {
            "problem": s.get("problem", ""),
            "hint_request": s.get("hint_request", {}),
            "student_code": s.get("code", ""),
            "student_question": s.get("question", ""),
            "confirmed_correction": s.get("confirmed_correction", ""),
            "student_clarifications": s.get("student_clarifications", ""),
            "hint_level": level,
            "tutoring_history": s.get("tutoring_history", []),
            "diagnosis": s.get("diagnosis", {}),
            "knowledge_hypothesis": s.get("knowledge_hypothesis", {}),
            "previous_hints": [x.get("hint", "") for x in s.get("events", [])
                               if x.get("kind") == "hint"],
        }
        approved_hint, review_history, fallback_reason = reviewed_text(
            llm, base, candidate, lambda data: llm.hint({**data, "level": level, "profile": s.get("profile", {})}).hint
        )
        any_leak = any(check["leaks_solution"] for check in review_history)
        used_fallback = not bool(approved_hint)
        text = approved_hint or safe_fallback(
            level, code=s.get("code", ""), corrected=bool(s.get("confirmed_correction"))
        )
        events = list(s.get("events", []))
        events.append({"kind": "hint", "level": level,
                       "hint": text, "leak": any_leak,
                       "reason": fallback_reason if used_fallback else "LLM-judge approved",
                       "judge_reviews": review_history,
                       "fallback": used_fallback})
        return {"hint_candidate": "", "hint_text": text, "leak_detected": any_leak,
                "hint_review": {"approved": not used_fallback,
                                "used_fallback": used_fallback,
                                "checks": review_history,
                                "fallback_reason": fallback_reason},
                "events": events}

    def full_solution(s: MentorState) -> dict[str, Any]:
        answer = llm.full_solution({
            "problem": s.get("problem", ""),
            "student_code": s.get("code", ""),
            "question": s.get("question", ""),
            "extra_context": s.get("extra_context", ""),
            "diagnosis": s.get("analysis_diagnosis") or s.get("diagnosis", {}),
            "execution": s.get("execution", {}),
            "hints_given": s.get("hints_given", 0),
            **({"profile": s["profile"], "assessment": s["assessment"]} if s.get("assessment") else {}),
        })
        return {"full_solution_text": answer.explanation + "\n" + answer.corrected_code,
                "final_status": "full_solution_given"}

    def record_action(s: MentorState, action: str) -> None:
        concept = s.get("diagnosis", {}).get("concept", "")
        event_key = f"{s.get('session_id','')}:{s.get('attempt',1)}:{s.get('hints_given',0)}:{action}"
        profiles.record(event_id=event_key, student_id=s.get("student_id", "anonymous"),
                        session_id=s.get("session_id", ""), event_type=action,
                        concept=concept, payload={"issue": s.get("current_issue", ""),
                            "hint_level": s.get("hint_level", 1), "leak": s.get("leak_detected", False),
                        "knowledge_gap_hypothesis": s.get("knowledge_hypothesis", {}).get("knowledge_gap_hypothesis", ""),
                         "hypothesis_status": "unconfirmed"})

    def student_actions(s: MentorState) -> dict[str, Any]:
        choice, updates = wait_for_student(s, {"type": "student_action", "hint": s.get("hint_text", ""),
                            "hint_level": s.get("hint_level", 1),
                            "actions": ["new_attempt", "request_hint", "finish"]})
        if not isinstance(choice, dict) or choice.get("action") not in {"new_attempt", "request_hint", "finish"}:
            raise InputError("Expected {'action': 'new_attempt' | 'request_hint' | 'finish'}")
        action = choice["action"]
        if action != "new_attempt":
            record_action(s, action)
        new_code = choice.get("code", "")
        return {**updates, "action": action, "pending_code": new_code if isinstance(new_code, str) else "",
                "pending_question": merge_fields(s, choice).get("question", ""),
                "chat_choice_set": isinstance(choice.get("want_chat"), bool),
                "chat_choice": bool(choice.get("want_chat", False)),
                "extra_choice_set": isinstance(choice.get("want_extra"), bool),
                "extra_choice": bool(choice.get("want_extra", False))}

    def route_action(s: MentorState) -> Literal["new_attempt", "requests_hint", "finishes"]:
        return {"new_attempt": "new_attempt", "request_hint": "requests_hint",
                "finish": "finishes"}[s["action"]]

    def requests_hint(s: MentorState) -> dict[str, Any]:
        return {}

    def new_attempt(s: MentorState) -> dict[str, Any]:
        code = s.get("pending_code", "")
        if not code.strip():
            answer, updates = wait_for_student(s, {"type": "new_attempt", "message": "Отправь новую версию кода.",
                                "accepted_fields": ["code", "question", "tests"]})
            if not isinstance(answer, dict) or not isinstance(answer.get("code"), str):
                raise InputError("Expected {'code': '...'}")
            changes = {**updates, **merge_fields(s, answer)}
        else:
            changes = {"code": code}
            if s.get("pending_question"):
                changes["question"] = s["pending_question"]
        if not changes.get("code", "").strip():
            raise InputError("New attempt must contain nonempty code")
        record_action(s, "new_attempt")
        return {**changes, "attempt": s.get("attempt", 1) + 1,
                "pending_code": "", "pending_question": "", "execution": {}, "diagnosis": {},
                "analysis_diagnosis": {},
                "analysis_error_text": "", "extra_context": s.get("student_clarifications", ""),
                "context_changed": False,
                "knowledge_hypothesis": {}, "hypothesis_version": ""}

    def finishes(s: MentorState) -> dict[str, Any]:
        profiles.record(event_id=f"{s.get('session_id','')}:finished:{s.get('attempt',1)}:{s.get('hints_given',0)}",
                        student_id=s.get("student_id", "anonymous"),
                        session_id=s.get("session_id", ""), event_type="session_finished",
                        concept=s.get("diagnosis", {}).get("concept", ""),
                        payload={"used_full_solution": bool(s.get("full_solution_text")),
                                 "knowledge_gap_hypothesis": s.get("knowledge_hypothesis", {}).get("knowledge_gap_hypothesis", ""),
                                 "hypothesis_status": "unconfirmed"})
        return {"final_status": "finished"}

    def wants_free_dialogue(s: MentorState) -> dict[str, Any]:
        """Развилка Да/Нет из НОВОГО рисунка. Выбор делает студент."""
        if s.get("chat_choice_set"):
            return {}
        answer = interrupt({"type": "free_dialogue_choice",
                            "question": "Хочешь обсудить знания и пробелы перед дополнительным заданием?",
                            "choices": ["yes", "no"]})
        if isinstance(answer, dict):
            answer = answer.get("choice", "")
        if answer not in {"yes", "no"}:
            raise InputError("Expected yes/no")
        return {"chat_choice_set": True, "chat_choice": answer == "yes"}

    def route_free_dialogue(s: MentorState) -> Literal["knowledge_dialogue", "wants_extra"]:
        return "knowledge_dialogue" if s.get("chat_choice", False) else "wants_extra"

    def knowledge_dialogue(s: MentorState) -> dict[str, Any]:
        """Разговор из ОДНОГО узла без дополнительного ребра на диаграмме.

        Многократные interrupt() в узле при resume переисполняются сначала.
        Ответы сохраняются по (session_id, turn) в SQLite, поэтому LLM
        не вызывается повторно для уже состоявшихся реплик при воспроизведении.
        """
        history: list[dict[str, str]] = []
        while True:
            reply = interrupt({
                "type": "knowledge_dialogue",
                "message": (history[-1]["answer"] if history else
                            "О чём хочешь поговорить? Я помогу разобрать ошибки и темы, которые стоит повторить."),
                "history": history[-6:],
                "actions": ["message", "done"],
            })
            if not isinstance(reply, dict) or reply.get("action") not in {"message", "done"}:
                raise InputError("Expected {'action': 'message', 'text': '...'} or {'action': 'done'}")
            if reply["action"] == "done":
                return {"dialogue_history": history, "chat_choice": False}
            question = str(reply.get("text") or "").strip()
            if not question:
                answer = "Напиши вопрос о своих знаниях, ошибках или изучении Python."
            else:
                previous = profiles.get_chat_turn(s.get("session_id", ""), len(history))
                if previous is not None:
                    if previous["question"] != question:
                        raise InputError("Chat replay changed previously accepted message")
                    answer = previous["answer"]
                else:
                    response = llm.knowledge_chat({
                        "message": question,
                        "history": history[-8:],
                        "profile": profiles.read(s.get("student_id", "anonymous")),
                        "diagnosis": s.get("diagnosis", {}),
                        "knowledge_hypothesis": s.get("knowledge_hypothesis", {}),
                    })
                    answer = response.answer
                    profiles.save_chat_turn(
                        student_id=s.get("student_id", "anonymous"),
                        session_id=s.get("session_id", ""),
                        turn=len(history), question=question, answer=answer,
                    )
            history.append({"question": question, "answer": answer})

    def wants_extra(s: MentorState) -> dict[str, Any]:
        if s.get("extra_choice_set"):
            return {}
        reply = interrupt({"type": "extra_task_choice", "question": "Хочешь дополнительное задание?",
                           "choices": ["yes", "no"]})
        if isinstance(reply, dict):
            reply = reply.get("choice", "")
        if reply not in {"yes", "no"}:
            raise InputError("Expected yes/no")
        return {"extra_choice": reply == "yes", "extra_choice_set": True}

    def route_extra(s: MentorState) -> Literal["extra_assignment", "__end__"]:
        return "extra_assignment" if s.get("extra_choice", False) else END

    def extra_assignment(s: MentorState) -> dict[str, Any]:
        observations = s.get("profile", {}).get("possible_difficulties", {})
        concept = max(observations, key=observations.get) if observations else (
            s.get("diagnosis", {}).get("concept", "python_basics"))
        return {"task_concept": concept}

    def generate_assignment(s: MentorState) -> dict[str, Any]:
        """Existing box «Создание условия задачи для студента»: MCP + LLM.

        MCP supplies a real source task; the LLM formulates the student-facing
        statement, using the profile without altering the task requirements.
        No LangGraph nodes or arrows are added. Demo mode uses labelled fixtures.
        """
        concept = s.get("task_concept", "python_basics")
        task = tasks.select_task(concept=concept, profile=s.get("profile", {}))
        return compose_assignment(s, task)

    def compose_assignment(s, task):
        concept = s.get("task_concept", "python_basics")
        if not task.problem.strip():
            raise InputError("MCP вернул пустое условие задачи")
        prepared = llm.compose_assignment({
            "mcp_task": task.problem,
            "mcp_source": task.source,
            "mcp_task_id": task.task_id,
            "requested_concept": concept,
            "profile_analysis": s.get("profile", {}).get("llm_analysis", {}),
        })
        statement = prepared.problem.strip()
        if not statement:
            raise InputError("LLM вернула пустое условие задачи")
        return {"problem": statement, "code": "", "question": "", "tests": [],
                "student_clarifications": "", "extra_context": "",
                "tutoring_history": [], "student_message": "", "student_intent": "",
                "confusion_topic": "", "understanding_status": "unverified",
                "hint_text": "", "hint_level": 0, "events": [],
                "generated_task": statement, "awaiting_generated_task": True,
                "diagnosis": {}, "analysis_diagnosis": {}, "execution": {},
                "hints_given": 0, "current_issue": "",
                "case_received": False, "extra_choice_set": False, "chat_choice_set": False,
                "chat_choice": False, "dialogue_history": [],
                "knowledge_hypothesis": {}, "hypothesis_version": "",
                "full_solution_text": "", "final_status": ""}

    # Keep exports explicit: local helpers must not become callable graph steps by accident.
    nodes = (
        start_question, practice_profile, student_input, load_profile, analyze_solution,
        enough_data, clarify_student, need_run, isolated_run, crashed, execution_result,
        analyze_error, logic_error, container_error, enrich_context, save_audit, error_exit,
        fix_hypothesis, current_hint, check_hint_leak, full_solution, student_actions,
        new_attempt, requests_hint, finishes, wants_free_dialogue, knowledge_dialogue,
        wants_extra, extra_assignment, generate_assignment,
    )
    routes = (
        route_start, route_enough, route_run, route_run_outcome, route_error,
        route_hint_budget, route_action, route_free_dialogue, route_extra,
    )
    return {fn.__name__: fn for fn in (*nodes, *routes, compose_assignment, record_action)}


def make_graph(llm: MentorLLM, profiles: StudentProfileStore,
               sandbox: Sandbox | None = None, checkpointer: Any = None,
               task_provider: TaskProvider | None = None):
    cp = checkpointer if checkpointer is not None else InMemorySaver()
    graph = StateGraph(MentorState)
    implementations = bind_steps(llm, profiles, sandbox, task_provider)
    for key in BLOCK_LABELS:
        graph.add_node(key, implementations[key])

    graph.add_edge(START, "start_question")
    graph.add_conditional_edges("start_question", implementations["route_start"],
                                {"student_input": "student_input", "practice_profile": "practice_profile"})
    graph.add_edge("practice_profile", "generate_assignment")
    graph.add_edge("student_input", "load_profile")
    graph.add_edge("load_profile", "analyze_solution")
    graph.add_edge("analyze_solution", "enough_data")
    graph.add_conditional_edges("enough_data", implementations["route_enough"],
        {"need_run": "need_run", "clarify_student": "clarify_student"})
    graph.add_edge("clarify_student", "enough_data")
    graph.add_conditional_edges("need_run", implementations["route_run"],
        {"isolated_run": "isolated_run", "fix_hypothesis": "fix_hypothesis"})
    graph.add_conditional_edges("isolated_run", implementations["route_run_outcome"],
        {"crashed": "crashed", "execution_result": "execution_result"})
    graph.add_edge("crashed", "analyze_error")
    graph.add_conditional_edges("analyze_error", implementations["route_error"],
        {"logic_error": "logic_error", "container_error": "container_error"})
    graph.add_edge("logic_error", "enrich_context")
    graph.add_edge("enrich_context", "enough_data")
    graph.add_edge("container_error", "save_audit")
    graph.add_edge("save_audit", "error_exit")
    graph.add_edge("error_exit", END)
    graph.add_edge("execution_result", "analyze_solution")
    graph.add_conditional_edges("fix_hypothesis", implementations["route_hint_budget"],
        {"current_hint": "current_hint", "full_solution": "full_solution"})
    graph.add_edge("current_hint", "check_hint_leak")
    graph.add_edge("check_hint_leak", "student_actions")
    graph.add_conditional_edges("student_actions", implementations["route_action"], {
        "new_attempt": "new_attempt", "requests_hint": "requests_hint", "finishes": "finishes"})
    graph.add_edge("new_attempt", "load_profile")
    graph.add_edge("requests_hint", "fix_hypothesis")
    graph.add_edge("full_solution", "finishes")
    graph.add_edge("finishes", "wants_free_dialogue")
    graph.add_conditional_edges("wants_free_dialogue", implementations["route_free_dialogue"],
        {"knowledge_dialogue": "knowledge_dialogue", "wants_extra": "wants_extra"})
    graph.add_edge("knowledge_dialogue", "wants_extra")
    graph.add_conditional_edges("wants_extra", implementations["route_extra"],
        {"extra_assignment": "extra_assignment", END: END})
    graph.add_edge("extra_assignment", "generate_assignment")
    graph.add_edge("generate_assignment", "student_input")
    return graph.compile(checkpointer=cp)
