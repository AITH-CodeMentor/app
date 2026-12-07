"""Serializable LangGraph state; all fields are JSON-checkpoint friendly."""
from __future__ import annotations

from typing import Any, TypedDict


class MentorState(TypedDict, total=False):
    session_id: str
    entry_mode: str  # own | practice
    case_received: bool
    task_concept: str  # selected topic for MCP LeetCode
    student_id: str
    problem: str
    code: str
    question: str
    tests: list[dict[str, str]]
    profile: dict[str, Any]
    generated_task: str
    awaiting_generated_task: bool

    # LLM diagnosis, deterministic gate results, and execution evidence
    diagnosis: dict[str, Any]
    analysis_diagnosis: dict[str, Any]
    enough: bool
    missing_question: str
    context_changed: bool
    extra_context: str
    run_required: bool
    execution: dict[str, Any]
    run_outcome: str   # success | crashed
    error_origin: str  # logic | container
    analysis_error_text: str
    attempt: int

    # Hint level and issue identity persist across attempts of the same concept
    current_issue: str
    knowledge_hypothesis: dict[str, Any]
    hypothesis_version: str
    hints_given: int
    hint_level: int
    hint_candidate: str
    hint_text: str
    leak_detected: bool
    hint_review: dict[str, Any]  # LLM-as-a-Judge decisions; not a guarantee
    full_solution_text: str

    # Human interaction
    action: str
    pending_code: str
    chat_choice: bool
    chat_choice_set: bool
    dialogue_history: list[dict[str, str]]
    extra_choice: bool
    extra_choice_set: bool

    # Persisted/terminal outcome
    final_status: str
    audit_reason: str
    events: list[dict[str, Any]]
