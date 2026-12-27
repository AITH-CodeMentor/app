"""Serializable LangGraph state; all fields are JSON-checkpoint friendly."""
from __future__ import annotations

from typing import Any, TypedDict


class MentorState(TypedDict, total=False):
    session_id: str
    entry_mode: str
    case_received: bool
    task_concept: str
    task_id: str
    student_id: str
    problem: str
    code: str
    question: str
    tests: list[dict[str, str]]
    profile: dict[str, Any]
    generated_task: str
    awaiting_generated_task: bool

    diagnosis: dict[str, Any]
    analysis_diagnosis: dict[str, Any]
    enough: bool
    missing_question: str
    context_changed: bool
    extra_context: str
    student_clarifications: str
    run_required: bool
    execution: dict[str, Any]
    run_outcome: str
    error_origin: str
    analysis_error_text: str
    attempt: int

    current_issue: str
    confirmed_correction: str
    knowledge_hypothesis: dict[str, Any]
    hypothesis_version: str
    hints_given: int
    hint_request: dict[str, Any]
    hint_level: int
    hint_candidate: str
    hint_text: str
    leak_detected: bool
    hint_review: dict[str, Any]
    full_solution_text: str

    action: str
    pending_code: str
    pending_question: str
    tutoring_turn: int
    tutoring_history: list[dict[str, str]]
    student_intent: str
    student_message: str
    confusion_topic: str
    understanding_status: str
    chat_choice: bool
    chat_choice_set: bool
    dialogue_history: list[dict[str, str]]
    extra_choice: bool
    extra_choice_set: bool

    final_status: str
    audit_reason: str
    events: list[dict[str, Any]]
