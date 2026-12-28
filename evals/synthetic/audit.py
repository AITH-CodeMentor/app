"""Reconcile saved free-text conversations with the actual MLflow tool calls."""

import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import mlflow

from .reports import write_json
from .schema import ROOT, Trace, profile_observation


@dataclass
class Audit:
    expect_classifier: bool = True
    counts: Counter = field(default_factory=Counter)
    mismatches: list = field(default_factory=list)
    inspect: list = field(default_factory=list)
    seen: set = field(default_factory=set)
    programs: dict = field(default_factory=dict)
    selections: list = field(default_factory=list)

    def check_turn(self, case, student, turn, trace):
        label = f"{case} t{turn.number} {turn.mlflow_trace_id}"
        self.counts["turns"] += 1
        self.counts["replays_checked"] += int(turn.replay_checked)
        if trace is None:
            self.mismatches.append((label, "missing trace"))
            return
        if trace.info.trace_id in self.seen:
            self.mismatches.append((label, "duplicate trace ID"))
        self.seen.add(trace.info.trace_id)
        spans = trace.data.spans
        roots = [s for s in spans if not s.parent_id]
        tags = trace.info.tags
        meta = trace.info.trace_metadata
        if (
            trace.info.trace_id != turn.mlflow_trace_id
            or "eval.move" in tags
            or tags.get("eval.case") != case
            or tags.get("eval.turn") != str(turn.number)
            or meta.get("mlflow.trace.session") != turn.session
            or meta.get("mlflow.trace.user") != student
        ):
            self.mismatches.append((label, "turn metadata or exposed actor intent"))
        text = turn.action.text
        if len(roots) != 1 or roots[0].name != "mentor.chat" or roots[0].inputs != {"text": text}:
            self.mismatches.append((label, "chat input"))
        elif roots[0].outputs != turn.reply or str(trace.info.state) != "OK":
            self.mismatches.append((label, "reply or status"))
        else:
            self.counts["exact_chat_input_and_reply"] += 1
            if roots[0].attributes.get("hints") != turn.hints:
                self.mismatches.append((label, "hint count"))
        models = [s for s in spans if s.name == "model"]
        tools = [s for s in spans if s.span_type == "TOOL" and not s.name.startswith("mcp.")]
        classifiers = [s for s in spans if s.name == "classify_intent"]
        if self.expect_classifier or classifiers:
            if len(classifiers) != 1:
                self.mismatches.append((label, f"expected one classification, got {len(classifiers)}"))
            else:
                self.check_intent(label, turn, classifiers[0], spans, models, tools)
        if models and any((s.inputs or {}).get("text") != text for s in models):
            self.mismatches.append((label, "model input"))
        elif models:
            self.counts["exact_model_input"] += 1
        for s in spans:
            if s.span_type == "LLM":
                usage = s.attributes.get("mlflow.chat.tokenUsage") or {}
                self.counts["mentor_tokens"] += usage.get("total_tokens", 0)
        decisions = [
            {"tool_call": {"id": s.attributes.get("tool_call_id"), "name": s.name, "args": s.inputs}}
            for s in tools
        ]
        if models and [s.outputs for s in models] != [*decisions, turn.reply]:
            self.mismatches.append((label, "model decisions differ from tools or final reply"))
        else:
            self.counts["matched_tool_calls"] += len(tools)
        snapshots = [s.outputs for s in spans if s.name == "profile_snapshot"]
        if self.expect_classifier or snapshots or "profile.changed" in tags:
            self.check_profile(label, turn, snapshots[0] if len(snapshots) == 1 and snapshots[0] else {})
        selected = False
        for tool in tools:
            self.counts[tool.name] += 1
            if tool.name == "pick_task":
                self.check_selection(label, turn, spans)
                if turn.reply == turn.task:
                    self.programs.pop(turn.session, None)
            if tool.name == "grade_user_topic" and classifiers:
                self.check_assessment(label, turn, tool.outputs or {})
            if tool.name in {"review_code", "run_code"}:
                selected |= self.check_program(label, turn, tool, spans)
        if selected != (turn.action.kind == "submit"):
            self.inspect.append((label, f"actor={turn.action.kind}, selected={selected}"))

    def check_selection(self, label, turn, spans):
        selections = [s.outputs or {} for s in spans if s.name == "select_candidate"]
        if not selections:  # Older runs may not have per-node traces.
            self.inspect.append((label, "missing candidate selection"))
            return
        outcome = selections[0]
        details = [
            s.inputs["titleSlug"] for s in spans
            if s.name.startswith("mcp.") and "titleSlug" in (s.inputs or {})
        ]
        composed = [(s.outputs or {}).get("generated_task") for s in spans if s.name == "compose_assignment"]
        refused = bool(outcome.get("refusal"))
        task_id = outcome.get("task_id", "")
        self.selections.append({
            "turn": label, "result": "no_match" if refused else "published", "task_id": task_id,
            "detail_calls": len(details), "reply_seconds": turn.seconds,
        })
        if len(selections) != 1 or len(details) > 5 or len(details) != len(set(details)):
            self.mismatches.append((label, "candidate or detail call count"))
        if refused:
            if composed or turn.reply != outcome["refusal"] or turn.task == turn.reply:
                self.mismatches.append((label, "declined task composed or published"))
        elif (
            (details and task_id not in details) or composed != [turn.reply]
            or turn.task != turn.reply or turn.hints
        ):
            self.mismatches.append((label, "selected source, active task or hint reset"))

    def check_intent(self, label, turn, span, spans, models, tools):
        self.counts["single_classification"] += 1
        output = span.outputs or {}
        decision = output.get("classification")
        calls = [s for s in spans if s.span_type == "LLM" and s.parent_id == span.span_id]
        loop = models + tools + [s for s in spans if s.name in {"compact", "commit_profile"}]
        reason = output.get("stop_reason", "unknown")
        if (decision or reason == "ambiguous") and len(calls) != 1:
            self.mismatches.append((label, f"expected one classifier LLM call, got {len(calls)}"))
        for call in calls:
            self.counts["classifier_llm_calls"] += 1
            usage = call.attributes.get("mlflow.chat.tokenUsage") or {}
            self.counts["classifier_tokens"] += usage.get("total_tokens", 0)
        if not decision:
            self.counts["stopped_before_model"] += 1
            if loop or turn.profile_events or output.get("reply") != turn.reply:
                self.mismatches.append((label, "stopped turn triggered work or changed reply"))
            if reason == "blocked" and any(s.span_type == "LLM" for s in spans):
                self.mismatches.append((label, "blocked turn reached LLM"))
            self.inspect.append((label, f"classifier stopped turn: {reason}"))
            return
        if not models or any(child.start_time_ns < span.end_time_ns for child in loop):
            self.mismatches.append((label, "model/tool order relative to classification"))
        intents = set(decision["intents"])
        restrictions = set(decision["restrictions"])
        names = [tool.name for tool in tools]
        if len(intents) > 1:
            self.counts["multiple_intents"] += 1
        if "get_solution" in names and (
            "request_solution" not in intents or restrictions & {"no_solution", "no_code", "verdict_only"}
        ):
            self.mismatches.append((label, "solution call without permission"))
        if "get_hint" in names:
            first = any(
                tool.name == "review_code"
                and isinstance(tool.outputs, dict)
                and tool.outputs.get("first_hint_available")
                for tool in tools[: names.index("get_hint")]
            )
            if restrictions & {"no_hints", "verdict_only"} or not (first or "request_hint" in intents):
                self.mismatches.append((label, "hint call without permission"))
        self.check_help(label, turn, spans, names)
        if "request_hint" in intents and "get_hint" not in names and (span.inputs or {}).get("hints", 0) < 3:
            self.inspect.append((label, "hint requested but no hint call"))
        if "request_hint" in intents and decision["has_learning_evidence"] and "get_hint" in names:
            if {"grade_user_topic", "review_code"}.intersection(names[: names.index("get_hint")]):
                self.counts["assessed_before_hint"] += 1
            else:
                self.inspect.append((label, "hint with unassessed evidence"))
        if turn.action.kind in {"hint", "solution"} and "request_" + turn.action.kind not in intents:
            self.inspect.append((label, "actor help label differs from classification"))

    def check_help(self, label, turn, spans, names):
        events = [e["type"] for e in turn.profile_events or []]
        hints = [s.outputs for s in spans if s.name == "check_hint_leak"]
        if hints or "hint_received" in events:
            hint = hints[0] if hints else {}
            review = hint.get("hint_review", {})
            if (
                len(hints) != 1
                or "get_hint" not in names
                or events.count("hint_received") != 1
                or hint.get("hint_text") != turn.reply
                or not (review.get("approved") or review.get("used_fallback"))
            ):
                self.mismatches.append((label, "hint review, publication or evidence"))
            else:
                self.counts["published_hints"] += 1
                self.counts["fallback_hints"] += int(review.get("used_fallback", False))
        solutions = [s for s in spans if s.name == "full_solution"]
        if solutions or "solution_received" in events:
            if (
                len(solutions) != 1
                or "get_solution" not in names
                or events.count("solution_received") != 1
                or (solutions[0].inputs or {}).get("hints_given") != 3
                or (solutions[0].outputs or {}).get("full_solution_text") != turn.reply
            ):
                self.mismatches.append((label, "solution budget, publication or evidence"))
            else:
                self.counts["published_solutions"] += 1

    def check_assessment(self, label, turn, assessment):
        events = [e for e in turn.profile_events or [] if e.get("source") == "grade_user_topic"]
        quote = assessment.get("quote", "")
        grounded = bool(quote.strip()) and quote in turn.action.text
        if events:
            if len(events) != 1 or not grounded or events[0].get("concept") != assessment.get("concept"):
                self.mismatches.append((label, "ungrounded or inconsistent assessment in profile"))
            else:
                self.counts["grounded_assessments"] += 1
        elif assessment.get("result") != "insufficient":
            reason = "assessment not recorded" if grounded else "assessment quote not verbatim"
            self.inspect.append((label, reason))

    def check_profile(self, label, turn, snapshot):
        state = snapshot.get("snapshot") or {}
        added = (snapshot.get("diff") or {}).get("events", {}).get("added", [])
        if (
            not state
            or state.get("learning_progress") != turn.progress_after
            or state.get("possible_difficulties") != turn.counts_after
            or [profile_observation(e) for e in added] != turn.profile_events
        ):
            self.mismatches.append((label, "profile snapshot or added evidence"))
        else:
            self.counts["matching_profile_snapshot"] += 1

    def check_program(self, label, turn, tool, spans):
        flows = [s for s in spans if s.parent_id == tool.span_id and s.name == f"subflow.{tool.name}"]
        if len(flows) != 1:
            self.inspect.append((label, "refused or missing subflow"))
            return False
        text = turn.action.text
        flow = flows[0].inputs or {}
        code = flow.get("incoming_code", flow.get("code", ""))
        quote = tool.inputs.get("code", "")
        problem = tool.inputs.get("problem", "").strip()
        if problem and flow.get("problem") != problem:
            self.inspect.append((label, "compare active task with supplied problem"))
        if tool.inputs.get("different_task"):
            if not problem or not quote or flow.get("problem") != problem or flow.get("clarifying"):
                self.mismatches.append((label, "different task used stale context"))
            else:
                self.counts["different_task"] += 1
        if not quote:
            previous = self.programs.get(turn.session)
            if previous and (previous == code or (not code and flow.get("clarifying"))):
                self.counts["saved_attempt"] += 1
            elif code:
                self.mismatches.append((label, "unknown program source"))
            else:
                self.inspect.append((label, "no program"))
            return False
        if quote != code or quote not in text:
            self.mismatches.append((label, "program not verbatim"))
            return False
        self.counts["verbatim_selection"] += 1
        self.programs[turn.session] = code
        for span in spans:
            if span.name == "classify_intent":
                role = (span.outputs or {}).get("classification", {}).get("code_role")
                if role != "submission":
                    self.inspect.append((label, f"selected code classified as {role}"))
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)\n```", text, re.S | re.I)
        if code in blocks:
            self.counts["whole_fenced_block"] += 1
        elif f"`{code}`" in text:
            self.counts["inline"] += 1
        elif blocks:
            self.inspect.append((label, "partial or different code block"))
        else:
            self.counts["plain"] += 1
        return True


def audit(directory):
    manifest = directory / "manifest.json"
    versions = json.loads(manifest.read_bytes()).get("versions") if manifest.exists() else None
    report = Audit(expect_classifier=not versions or "src/code_mentor/intent.py" in versions)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path in sorted(directory.glob("*.trace.json")):
            case = path.name.removesuffix(".trace.json")
            saved = Trace.model_validate_json(path.read_bytes())
            report.counts["cases"] += 1
            report.programs.clear()
            turns = saved.turns()
            traces = pool.map(
                lambda t: mlflow.get_trace(t.mlflow_trace_id) if t.mlflow_trace_id else None, turns
            )
            for turn, trace in zip(turns, traces):
                report.check_turn(case, saved.student_id, turn, trace)
    if not report.counts["turns"]:
        raise ValueError(f"No recorded turns in {directory}")
    result = {
        "counts": report.counts, "mismatches": report.mismatches,
        "inspect": report.inspect, "selections": report.selections,
    }
    write_json(directory / "free-text-audit.json", result)
    return result


def main():
    from dotenv import dotenv_values

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    settings = {**dotenv_values(ROOT.parents[1] / ".env"), **os.environ}
    mlflow.set_tracking_uri(settings.get("MLFLOW_TRACKING_URI") or "http://127.0.0.1:5001")
    result = audit(args.directory)
    print(dict(result["counts"]))
    for key in ("mismatches", "inspect"):
        print(f"{key}: {len(result[key])}")
        for label, detail in result[key]:
            print(f"{label}: {detail}")
    return int(bool(result["mismatches"]))


if __name__ == "__main__":
    raise SystemExit(main())
