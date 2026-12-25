"""Small service layer around LangGraph interrupts and checkpoints."""
from __future__ import annotations

import os
from threading import Lock
from typing import Any

from langgraph.types import Command

from .graph import make_graph
from .llm import DemoMentor, OpenAIMentor
from .profile import StudentProfileStore
from .sandbox import DisabledSandbox, DockerSandbox
from .tasks import (MCPLeetCodeTaskProvider, DemoTaskProvider,
                    UnconfiguredLeetCodeTaskProvider)


def real_mentor() -> OpenAIMentor:
    if model := os.getenv("CODE_MENTOR_OPENCODE_MODEL"):
        return OpenAIMentor(opencode_model=model)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY or CODE_MENTOR_OPENCODE_MODEL for real mode")
    max_tokens = os.getenv("OPENAI_MAX_TOKENS")
    return OpenAIMentor(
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
        self.profiles = profiles
        self._session_locks = tuple(Lock() for _ in range(64))

    @staticmethod
    def config(thread_id: str):
        return {"configurable": {"thread_id": thread_id}}

    def _session_lock(self, session_id: str):
        return self._session_locks[hash(session_id) % len(self._session_locks)]

    def start(self, session_id: str, student_id: str, mode: str = "",
              topic: str = "", problem: str = "", code: str = "",
              question: str = "", tests: list[dict[str, str]] | None = None):
        """mode = 'own' or 'practice'; omit it to pause at start_question."""
        if not session_id or not student_id:
            raise ValueError("session_id and student_id are required")
        if mode and mode not in {"own", "practice"}:
            raise ValueError("mode must be 'own' or 'practice'")
        initial = {"session_id": session_id, "student_id": student_id,
                   "entry_mode": mode, "task_concept": topic,
                   "case_received": bool(problem or code),
                   "problem": problem, "code": code, "question": question,
                   "tests": tests or [], "attempt": 1, "hints_given": 0,
                   "events": [], "extra_choice_set": False, "chat_choice_set": False}
        config = self.config(session_id)
        with self._session_lock(session_id):
            owner = self.graph.get_state(config).values.get("student_id")
            if owner is not None and owner != student_id:
                raise ValueError("Session ID is already in use")
            result = self.graph.invoke(initial, config=config)
            return self.present(result, session_id)

    def resume(self, session_id: str, answer: Any):
        config = self.config(session_id)
        with self._session_lock(session_id):
            state = self.graph.get_state(config)
            if not state.next:
                raise ValueError("Session is not waiting for an answer (or has ended)")
            result = self.graph.invoke(Command(resume=answer), config=config)
            return self.present(result, session_id)

    def delete_session(self, session_id: str, student_id: str) -> bool:
        with self._session_lock(session_id):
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
