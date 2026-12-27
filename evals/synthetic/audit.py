"""Reconcile saved free-text conversations with the actual MLflow tool calls."""

import argparse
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
    counts: Counter = field(default_factory=Counter)
    mismatches: list = field(default_factory=list)
    inspect: list = field(default_factory=list)
    seen: set = field(default_factory=set)
    programs: dict = field(default_factory=dict)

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
        if not models or any((s.inputs or {}).get("text") != text for s in models):
            self.mismatches.append((label, "model input"))
        else:
            self.counts["exact_model_input"] += 1
        tools = [s for s in spans if s.span_type == "TOOL" and not s.name.startswith("mcp.")]
        decisions = [
            {"tool_call": {"id": s.attributes.get("tool_call_id"), "name": s.name, "args": s.inputs}}
            for s in tools
        ]
        if [s.outputs for s in models] != [*decisions, turn.reply]:
            self.mismatches.append((label, "model decisions differ from tools or final reply"))
        else:
            self.counts["matched_tool_calls"] += len(tools)
        snapshots = [s.outputs for s in spans if s.name == "profile_snapshot"]
        if snapshots or "profile.changed" in tags:
            self.check_profile(label, turn, snapshots[0] if len(snapshots) == 1 and snapshots[0] else {})
        selected = False
        for tool in tools:
            self.counts[tool.name] += 1
            if tool.name == "pick_task" and turn.reply == turn.task:
                self.programs.pop(turn.session, None)
            if tool.name in {"review_code", "run_code"}:
                selected |= self.check_program(label, turn, tool, spans)
        if selected != (turn.action.kind == "submit"):
            self.inspect.append((label, f"actor={turn.action.kind}, selected={selected}"))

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
    report = Audit()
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
    result = {"counts": report.counts, "mismatches": report.mismatches, "inspect": report.inspect}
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
