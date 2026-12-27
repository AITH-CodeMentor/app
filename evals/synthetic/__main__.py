from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from langchain_core.callbacks import get_usage_metadata_callback

from . import judge, simulator
from .calibration import calibrate
from .contrast import PROFILE_CASES, compare
from .reports import RATED, load_cases, report, write_json
from .runtime import live_platform, subscription
from .schema import ROOT, Trace, catalog, load_config

SMOKE = ["S01", "S02", "S03", "S07", "S10"]


def selection(args, stories, config):
    regular = [k for k in stories if not k.startswith("H")]
    suites = {
        "smoke": SMOKE,
        "profiles": PROFILE_CASES,
        "regression": [k for k in stories if k.startswith("S")],
        "journeys": [k for k in stories if k.startswith("J")],
        "all": regular,
        "extended": regular,
        "holdout": [k for k in stories if k.startswith("H")],
        "benchmark": stories,
    }
    keys = args.story or suites[args.suite]
    repetitions = args.repetitions
    if args.suite == "extended" and args.persona:
        raise ValueError("Extended already runs every persona")
    if not keys or (repetitions is not None and not 1 <= repetitions <= 100) or len(keys) != len(set(keys)):
        raise ValueError("Select distinct stories and 1..100 repetitions")
    for key in keys:
        story = stories[key]
        repeat = args.suite == "regression" or (args.suite == "benchmark" and not key.startswith("H"))
        personas = config.personas if args.suite == "extended" else [args.persona or story.persona]
        for persona in personas:
            for i in range(repetitions or (3 if repeat else 1)):
                trace = Trace(
                    story=story.model_copy(update={"persona": persona}),
                    persona=config.personas[persona],
                    student_id=uuid4().hex,
                    models=config.models,
                )
                yield f"{key}-{persona}-{i + 1:02d}", trace


def grade(directory, key, trace, model, name):
    if trace.error:
        print(f"{key}: {trace.error}", flush=True)
        return
    print(f"{key}: judging {len(trace.turns())} turns", flush=True)
    result = {"judge": name}
    with get_usage_metadata_callback() as usage:
        try:
            result["review"] = judge.evaluate(trace, model).model_dump()
        except Exception as exc:
            result["error"] = f"judge: {simulator.error_text(exc)}"
            print(f"{key}: {result['error']}", flush=True)
    result["usage"] = usage.usage_metadata
    write_json(directory / f"{key}.review.json", result)


def source_versions():
    files = [*ROOT.glob("*.py"), *(ROOT.parents[1] / "src/code_mentor").glob("*.py")]
    return {str(p.relative_to(ROOT.parents[1])): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def manifest(directory, config, command, cases=()):
    directory.mkdir(parents=True, exist_ok=False)
    write_json(
        directory / "manifest.json",
        {
            "time": datetime.now(timezone.utc).isoformat(),
            "models": config.models.model_dump(),
            "auth": "chatgpt",
            "command": command,
            "cases": list(cases),
            "versions": source_versions(),
        },
    )


def recover(source, directory, cases):
    previous = json.loads((source / "manifest.json").read_bytes())
    current = json.loads((directory / "manifest.json").read_bytes())
    if (
        previous["command"] != "run"
        or previous["models"] != current["models"]
        or sorted(previous["cases"]) != sorted(current["cases"])
    ):
        raise ValueError("Retry requires the same live cases and models")
    for path, digest in current["versions"].items():
        if path.startswith("src/") or Path(path).stem in {"simulator", "runtime", "schema", "judge"}:
            if previous["versions"].get(path) != digest:
                raise ValueError(f"Retry would mix different versions of {path}")
    rows, _ = load_cases(source)
    by_key = {row["case"]: row for row in rows}
    pending = []
    retries = {}
    for key, fresh in cases:
        row = by_key[key]
        path = source / f"{key}.trace.json"
        trace = Trace.model_validate_json(path.read_bytes()) if path.exists() else None
        if trace and (
            trace.story != fresh.story or trace.persona != fresh.persona or trace.models != fresh.models
        ):
            raise ValueError(f"Retry would mix different specifications for {key}")
        if row["status"] in RATED:
            shutil.copyfile(path, directory / path.name)
            shutil.copyfile(source / f"{key}.review.json", directory / f"{key}.review.json")
            continue
        complete = (
            trace
            and not trace.error
            and row["status"] != "invalid_actor"
            and len(trace.episodes) == len(trace.story.lessons)
            and all(ep.reflection and ep.after and ep.stop != "error" for ep in trace.episodes)
        )
        if complete:
            shutil.copyfile(path, directory / path.name)
        pending.append((key, trace if complete else fresh))
        retries[key] = {
            "status": row["status"],
            "error": row["error"],
            "action": "grade" if complete else "simulate",
        }
    write_json(directory / "recovery.json", {"source": str(source), "retries": retries})
    print(f"Retained {len(cases) - len(pending)} rated runs; retrying {len(pending)}", flush=True)
    return pending


def run_case(directory, client, clients, key, trace):
    def save():
        write_json(directory / f"{key}.trace.json", trace.model_dump())

    if not trace.episodes:
        print(f"Starting {key}", flush=True)
        with get_usage_metadata_callback() as usage:
            simulator.simulate(client, clients["actor"], trace, save, run=directory.name, case=key)
        trace.usage = usage.usage_metadata
        save()
    grade(directory, key, trace, clients["judge"], trace.models.judge)


def run(args, config, directory):
    cases = list(selection(args, catalog(config, args.catalog), config))
    manifest(directory, config, "run", (key for key, _ in cases))
    if args.retry_from:
        cases = recover(args.retry_from, directory, cases)
        if not cases:
            return
    if all(trace.episodes for _, trace in cases):
        from code_mentor.chatgpt import chat_model

        clients = {"judge": chat_model(config.models.judge)}
        platform = nullcontext()
    else:
        clients = subscription(config.models)
        platform = live_platform(config.models.mentor)
    cases.sort(key=lambda pair: -sum(lesson.turns for lesson in pair[1].story.lessons))
    with platform as client, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_case, directory, client, clients, key, trace) for key, trace in cases]
        for future in futures:
            future.result()


def rejudge(args, config, directory):
    from code_mentor.chatgpt import chat_model

    files = sorted(args.source.glob("*.trace.json"))
    if not files:
        raise ValueError("No traces to rejudge")
    manifest(directory, config, "rejudge", (p.name.removesuffix(".trace.json") for p in files))
    model = chat_model(config.models.judge)
    for file in files:
        trace = Trace.model_validate_json(file.read_bytes())
        (directory / file.name).write_bytes(file.read_bytes())
        grade(directory, file.name.removesuffix(".trace.json"), trace, model, config.models.judge)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthetic student E2E evaluation")
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="Validate and list stories offline")
    live = commands.add_parser("run", help="Run through ChatGPT and an isolated live HTTP server")
    replay = commands.add_parser("rejudge", help="Judge saved traces with no student or mentor calls")
    contrast = commands.add_parser("contrast", help="Compare matched cold, list and dictionary profiles")
    contrast.add_argument("source", type=Path)
    render = commands.add_parser("report", help="Render saved results offline")
    controls = commands.add_parser("calibrate", help="Check the external judge against labeled controls")
    controls.add_argument("--labels", type=Path, default=ROOT / "controls.jsonl")
    for command in [listing, live]:
        command.add_argument("--catalog", type=Path, default=ROOT / "stories.toml")
    suite = live.add_mutually_exclusive_group()
    suite.add_argument("--story", action="append")
    suite.add_argument(
        "--suite",
        choices=["smoke", "profiles", "regression", "journeys", "all", "extended", "holdout", "benchmark"],
        default="smoke",
    )
    live.add_argument("--persona")
    live.add_argument("--repetitions", type=int)
    live.add_argument("--workers", type=int, choices=range(1, 13), default=1, help="Concurrent students")
    live.add_argument(
        "--retry-from", type=Path, help="Keep rated cases and retry only unrated ones in a fresh directory"
    )
    for command in [replay, render]:
        command.add_argument("source", type=Path)
    for command in [live, replay, render]:
        command.add_argument("--baseline", type=Path)
        command.add_argument("--strict", action="store_true", help="Fail on flagged or invalid simulations")
    for command in [live, replay, controls, contrast]:
        command.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "report":
            directory = args.source
        else:
            config = load_config(args.config)
            if args.command == "list":
                for key, story in catalog(config, args.catalog).items():
                    print(f"{key}  {len(story.lessons)}  {story.name}")
                return 0
            directory = args.out or Path("evals/runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            print(f"Artifacts: {directory}", flush=True)
            if args.command in ("calibrate", "contrast"):
                from code_mentor.chatgpt import chat_model

                manifest(directory, config, args.command)
                model = chat_model(config.models.judge)
                if args.command == "contrast":
                    compare(args.source, directory, model)
                    return 0
                return calibrate(args.labels, directory, model)
            if args.command == "run":
                run(args, config, directory)
            else:
                rejudge(args, config, directory)
        summary = report(directory, args.baseline)
        statuses = {r["status"] for r in summary["cases"]}
        if statuses & {"error", "unjudged"}:
            return 2
        return int(args.strict and statuses != {"scored"})
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
