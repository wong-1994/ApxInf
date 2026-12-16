"""Start and manage a paired optimization experiment from chat or a terminal."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from model_opt_loop import write_json
from model_opt_paired import run_paired, validate_paired

LIMITS = ("rounds", "stop_after_round", "miss_limit", "time_limit")


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def status(root):
    run = root / "ralph"
    job = read_json(root / "job.json")
    state = read_json(run / "paired-state.json")
    with (root / "job.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            running = False
        except BlockingIOError:
            running = True
    phase = state.get("status", "starting")
    if running:
        phase = "stopping" if (root / "stop").exists() else "running"
    elif not job:
        phase = "unknown"
    elif job.get("exit_code") and phase not in {"blocked", "timeout", "interrupted", "error"}:
        phase = "error"
    elif phase in {"starting", "running"}:
        phase = "interrupted"
    rounds = sorted((p for p in run.glob("round-*") if p.name[6:].isdigit()),
                    key=lambda p: int(p.name[6:]))
    latest = rounds[-1] if rounds else None
    result = read_json(latest / "record.json") if latest else {}
    return {"experiment": root.name, "state": phase, "harness": job.get("harness"),
            "active_round": state.get("active_round"), "completed_rounds": state.get("completed_rounds", 0),
            "best_commit": state.get("best_commit"), "best_round": state.get("best_round"),
            "best_p50_ms": state.get("best_p50_ms"), "detail": state.get("detail"),
            "last_result": result.get("result"), "usage": result.get("usage"),
            "events": str(latest / "events.jsonl") if latest else None,
            "log": str(root / "runner.log"), "directory": str(root)}


def start(args, root, workspace):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "job.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("experiment is already running") from None
        saved_path = root / "request.json"
        request = read_json(saved_path)
        if args.action == "start" and args.config:
            requested = json.loads(args.config.read_text())
            if request and requested != request:
                raise ValueError("use a new experiment name for a different request")
            request = requested
        if not isinstance(request, dict) or not isinstance(request.get("objective"), str) or not request["objective"].strip():
            raise ValueError("supply a request JSON with an objective, build and verify commands")
        if not isinstance(request.get("context", ""), str):
            raise ValueError("workload context must be text")
        if args.action == "answer" and read_json(root / "ralph/paired-state.json").get("status") != "blocked":
            raise ValueError("answer requires a blocked experiment")
        if args.action == "answer" and not args.text.strip():
            raise ValueError("answer must contain text")
        config = {key: value for key, value in request.items() if key not in ("objective", "context")}
        objective = request["objective"]
        if request.get("context"):
            objective += "\nWorkload:\n" + request["context"]
        previous = read_json(root / "job.json")
        if read_json(root / "ralph/paired-state.json").get("status") == "done":
            return
        limits = {key: getattr(args, key, None) if getattr(args, key, None) is not None
                  else previous.get("limits", {}).get(key) for key in LIMITS}
        params = argparse.Namespace(experiment=args.experiment, objective=objective,
                                    paired_config=root / "paired.json", **limits)
        write_json(params.paired_config, config)
        validate_paired(params, workspace)
        write_json(saved_path, request)
        if args.action == "answer":
            with (root / "ralph/operator.txt").open("a") as out:
                print(args.text, file=out)
        (root / "stop").unlink(missing_ok=True)
        job = {"harness": config.get("harness", "codex"),
               "limits": limits, "objective": objective}
        write_json(root / "job.json", job)
        argv = [sys.executable, "-B", str(Path(__file__).resolve()), "_worker", str(lock.fileno()), str(root)]
        try:
            with (root / "runner.log").open("a") as out:
                subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                 pass_fds=(lock.fileno(),), start_new_session=True)
        except OSError:
            write_json(root / "job.json", {**job, "exit_code": 1})
            raise


def worker(fd, root):
    job = read_json(root / "job.json")
    params = argparse.Namespace(experiment=root.name, objective=job["objective"],
                                paired_config=root / "paired.json", **job["limits"])
    code = 1
    try:
        code = run_paired(params, root.parents[1], stop_requested=root / "stop")
    finally:
        write_json(root / "job.json", {**job, "exit_code": code})
        os.close(fd)
    return code


def main():
    if sys.argv[1:2] == ["_worker"]:
        return worker(int(sys.argv[2]), Path(sys.argv[3]))
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("start", "status", "answer", "stop", "list"):
        sub = actions.add_parser(action)
        sub.add_argument("--workspace", required=True, type=Path, help="dedicated experiment checkout")
        if action != "list":
            sub.add_argument("experiment")
        if action == "start":
            sub.add_argument("--config", type=Path)
            for key in LIMITS:
                sub.add_argument("--" + key.replace("_", "-"), type=float if key == "time_limit" else int)
        if action == "answer":
            sub.add_argument("text")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    base = workspace / "devlocal"
    try:
        if args.action == "list":
            data = [status(path) for path in sorted(base.glob("*")) if (path / "job.json").is_file()]
        else:
            if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.experiment):
                raise ValueError("use a kebab-case experiment name")
            root = base / args.experiment
            if args.action != "start" and not (root / "job.json").is_file():
                raise ValueError(f"unknown experiment: {args.experiment}")
            if args.action in {"start", "answer"}:
                start(args, root, workspace)
            elif args.action == "stop":
                with (root / "job.lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        (root / "stop").touch()
            data = status(root)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
