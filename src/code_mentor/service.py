"""Small service layer around LangGraph interrupts and checkpoints."""
from __future__ import annotations

import os
from pathlib import Path
from threading import Lock
from typing import Any

from langgraph.types import Command

from . import tracing
from .agent import CHAT_PREFIX, PREFIX, Tutor
from .errors import InputError
from .graph import make_graph
from .llm import DemoMentor, OpenAIMentor
from .profile import StudentProfileStore
from .sandbox import DisabledSandbox, DockerSandbox
from .tasks import (MCPLeetCodeTaskProvider, DemoTaskProvider,
                    UnconfiguredLeetCodeTaskProvider)


def auth_mode(settings):
    key = settings.get("OPENAI_API_KEY") or settings.get("OPENAI_API_KEY_FILE")
    mode = settings.get("CODE_MENTOR_AUTH", "api" if key else "chatgpt")
    if mode not in {"api", "chatgpt"}:
        raise RuntimeError("CODE_MENTOR_AUTH must be chatgpt or api")
    return mode


def real_mentor() -> OpenAIMentor:
    if auth_mode(os.environ) == "chatgpt":
        return OpenAIMentor(model=os.getenv("CODE_MENTOR_CHATGPT_MODEL") or "gpt-6-luna", chatgpt=True)
    if key_file := os.getenv("OPENAI_API_KEY_FILE"):
        path = Path(key_file)
        if not path.is_file() or path.stat().st_mode & 0o077:
            raise RuntimeError("OPENAI_API_KEY_FILE must be a private file (chmod 600)")
        api_key = path.read_text().strip()
    else:
        api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY for CODE_MENTOR_AUTH=api")
    max_tokens = os.getenv("OPENAI_MAX_TOKENS")
    return OpenAIMentor(
        api_key=api_key,
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        judge_model=os.getenv("OPENAI_JUDGE_MODEL") or None,
        max_tokens=int(max_tokens) if max_tokens else None,
    )


def make_dependencies():
    mode = os.getenv("CODE_MENTOR_MODE", "real").lower()
    if mode == "mock":
        llm = DemoMentor()
    elif mode == "real":
        llm = real_mentor()
    else:
        raise ValueError("CODE_MENTOR_MODE must be real or mock")
    runner = DockerSandbox() if os.getenv("CODE_MENTOR_DOCKER") == "1" else DisabledSandbox()
    profiles = StudentProfileStore(os.getenv("CODE_MENTOR_PROFILE_DB", "profiles.sqlite3"))
    if mode == "mock":
        task_provider = DemoTaskProvider()
    elif os.getenv("CODE_MENTOR_MCP_URL") and os.getenv("CODE_MENTOR_MCP_TOOL"):
        task_provider = MCPLeetCodeTaskProvider.from_env()
    else:
        task_provider = UnconfiguredLeetCodeTaskProvider()
    return llm, profiles, runner, task_provider


class MentorService:
    def __init__(self, llm, profiles, runner=None, checkpointer=None, task_provider=None):
        self.graph = make_graph(llm, profiles, runner, checkpointer=checkpointer,
                                task_provider=task_provider)
        self.tracer = tracing.configure()
        self.tutor = Tutor(llm, profiles, self.graph.checkpointer, runner=runner,
                           task_provider=task_provider, tracer=self.tracer)
        self.profiles = profiles
        self._session_locks = tuple(Lock() for _ in range(64))

    @staticmethod
    def config(thread_id: str):
        return {"configurable": {"thread_id": thread_id}}

    def _session_lock(self, session_id: str):
        if session_id.startswith(PREFIX):
            raise InputError("Reserved session ID")
        return self._session_locks[hash(session_id) % len(self._session_locks)]

    def start(self, session_id: str, student_id: str, mode: str = "",
              topic: str = "", problem: str = "", code: str = "",
              question: str = "", tests: list[dict[str, str]] | None = None,
              *, text: str | None = None, attachment: str = ""):
        """Chat uses the tutor. Own and practice are structured workflow sessions."""
        if not session_id or not student_id:
            raise InputError("session_id and student_id are required")
        if mode and mode not in {"own", "practice", "chat"}:
            raise InputError("mode must be 'own', 'practice' or 'chat'")
        if (text is not None or attachment) and (mode != "chat" or question or problem or code):
            raise InputError("Для чата пришли одно сообщение text и, при необходимости, файл attachment.")
        initial = {"session_id": session_id, "student_id": student_id,
                   "entry_mode": mode, "task_concept": topic,
                   "case_received": bool(problem or code),
                   "problem": problem, "code": code, "question": question,
                   "tests": tests or [], "attempt": 1, "hints_given": 0,
                   "events": [], "extra_choice_set": False, "chat_choice_set": False}
        config = self.config(session_id)
        with self._session_lock(session_id):
            owner = self.graph.get_state(config).values.get("student_id")
            if self.tutor.state(session_id) or (mode == "chat" and owner is not None):
                raise InputError("Session ID is already in use")
            if mode == "chat":
                return self.tutor.turn(session_id, student_id, text if text is not None else question,
                                       code, topic, problem=problem, attachment=attachment)
            if owner is not None and owner != student_id:
                raise InputError("Session ID is already in use")
            inputs = {"question": question, "topic": topic, "problem": problem, "code": code}
            return self._workflow(initial, config, mode, session_id, student_id, inputs)

    def resume(self, session_id: str, answer: Any):
        config = self.config(session_id)
        with self._session_lock(session_id):
            if chat := self.tutor.state(session_id):
                if not isinstance(answer, dict) or answer.get("action") != "message":
                    raise InputError("Ожидается сообщение.")
                return self.tutor.turn(session_id, chat["student_id"], answer.get("text", ""),
                                       answer.get("code", ""), attachment=answer.get("attachment", ""),
                                       turn_id=answer.get("turn_id"))
            state = self.graph.get_state(config)
            if not state.next:
                raise InputError("Session is not waiting for an answer (or has ended)")
            inputs = answer if isinstance(answer, dict) else {"answer": answer}
            return self._workflow(Command(resume=answer), config, state.values.get("entry_mode"),
                                  session_id, state.values["student_id"], inputs)

    def _workflow(self, data, config, mode, session_id, student_id, inputs):
        fields = ("question", "text", "topic", "problem", "code", "action", "choice", "extra_context", "answer")
        visible = {key: inputs[key] for key in fields if inputs.get(key)}
        with tracing.turn(
            self.tracer, config, mode or "workflow", session_id, student_id, visible, profiles=self.profiles
        ) as trace:
            result = self.graph.invoke(data, config=trace.config)
            response = self.present(result, session_id)
            prompt = next((p["value"] for p in response["waiting_for"]), {})
            reply = "\n".join(filter(None, (prompt.get("problem"), prompt.get("message"),
                                           prompt.get("question"), prompt.get("hint"), response["full_solution"])))
            trace.reply(
                reply or response["final_status"],
                status=response["status"],
                next_nodes=response["next_nodes"],
                hints=response["hints_given"],
            )
            return response

    def delete_session(self, session_id: str, student_id: str) -> bool:
        with self._session_lock(session_id):
            if chat := self.tutor.state(session_id):
                if chat["student_id"] != student_id:
                    return False
                for thread in chat.get("workflow_ids", []):
                    self.profiles.delete_session(thread, student_id)
                    self.graph.checkpointer.delete_thread(thread)
                self.profiles.delete_session(CHAT_PREFIX + session_id, student_id)
                self.graph.checkpointer.delete_thread(CHAT_PREFIX + session_id)
                return True
            state = self.graph.get_state(self.config(session_id))
            if state.values and state.values.get("student_id") != student_id:
                return False
            self.profiles.delete_session(session_id, student_id)
            self.graph.checkpointer.delete_thread(session_id)
            return True

    def present(self, result: dict[str, Any], session_id: str):
        interrupts = result.get("__interrupt__", ())
        paused = [{"value": obj.value, "id": getattr(obj, "id", None)} for obj in interrupts]
        discussing = any(item["value"].get("type") == "tutoring_reply" for item in paused)
        state = self.graph.get_state(self.config(session_id))
        s = state.values
        return {"session_id": session_id, "status": "waiting" if state.next else "ended",
                "waiting_for": paused,
                "hint": "" if discussing else s.get("hint_text", ""), "hint_level": s.get("hint_level", 0),
                "hints_given": s.get("hints_given", 0),
                "full_solution": s.get("full_solution_text", ""),
                "generated_task": s.get("generated_task", ""),
                "knowledge_hypothesis": s.get("knowledge_hypothesis", {}),
                "dialogue_history": s.get("dialogue_history", []),
                "final_status": s.get("final_status", ""),
                "audit_reason": s.get("audit_reason", ""),
                "next_nodes": list(state.next)}

    def profile(self, student_id: str):
        return self.profiles.read(student_id)
