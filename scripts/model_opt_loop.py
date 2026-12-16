"""Run serial optimization attempts and record each version's measured cost."""

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import model_opt_harness as harnesses

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def schema():
    fields = {
        "decision": {"type": "string", "enum": ["continue", "done", "blocked"]},
        "version": {"type": ["string", "null"]},
        "baseline_version": {"type": ["string", "null"]},
        "metric_and_unit": {"type": ["string", "null"]},
        "baseline": {"type": ["number", "null"]},
        "candidate": {"type": ["number", "null"]},
        "correctness": {"type": "string", "enum": ["pass", "fail", "unmeasured"]},
        "evidence": {"type": "string"},
        "handoff": {"type": "string"},
    }
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def run_command(argv, *, input=None, timeout=None, **kwargs):
    with subprocess.Popen(argv, start_new_session=True, **kwargs) as process:
        try:
            process.communicate(input=input, timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, argv)


def attempt(workspace, run, task, directory, *, instructions="", timeout=None, settings=None):
    settings = settings or {}
    harness = settings.get("harness", "codex")
    prefix = settings.get("agent_prefix", [])
    directory.mkdir()
    prompt = (
        f"{(ROOT / 'skills/model-optimize/SKILL.md').read_text()}\n"
        "This prompt defines the experiment. Work in the current checkout.\n"
        f"Objective: {task}\nExperiment history: {run.relative_to(workspace)}/round-*/record.json.\n"
        f"Save this version's evidence in {directory.relative_to(workspace)}. "
        "Return the baseline and candidate measurements in the same metric and unit, "
        "using null for unavailable measurements. Identify both source versions. "
        "In handoff identify the best verified version, stop reason or next lead."
        f"\n{instructions}"
    )
    (directory / "prompt.txt").write_text(prompt)
    result = directory / "result.json"
    events = directory / "events.jsonl"
    started = time.monotonic()
    record = {"status": "interrupted", "result": None, "harness": harness}
    try:
        argv = harnesses.command(harness, harnesses.executable(harness, settings), run, result)
        if harness == "dsh":
            prompt += "\nReturn exactly one JSON object with this schema:\n" + json.dumps(schema())
            (directory / "prompt.txt").write_text(prompt)
        with events.open("w") as out, (directory / "stderr.log").open("w") as err:
            run_command(
                [*prefix, *argv],
                stdin=subprocess.PIPE, input=prompt, text=True, stdout=out, stderr=err,
                cwd=workspace, timeout=timeout,
            )
        data = harnesses.read_result(harness, events, result)
        # A malformed final message must never start another paid iteration.
        if not isinstance(data, dict) or data.keys() != schema()["properties"].keys():
            raise ValueError("incomplete structured result")
        decision = data["decision"]
        if decision not in schema()["properties"]["decision"]["enum"]:
            raise ValueError("invalid loop decision")
        if data["correctness"] not in schema()["properties"]["correctness"]["enum"] or any(
            data[field] is not None and not isinstance(data[field], str)
            for field in ("version", "baseline_version", "metric_and_unit")
        ) or any(not isinstance(data[field], str) for field in ("evidence", "handoff")):
            raise ValueError("invalid structured result fields")
        if harness != "codex":
            write_json(result, data)
        record.update(status=decision, result=data)
    except subprocess.TimeoutExpired as error:
        record.update(status="timeout", error=str(error))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        record.update(status="error", error=str(error))
    finally:
        record.update(elapsed_seconds=round(time.monotonic() - started, 3),
                      usage=harnesses.read_usage(harness, events) if events.exists() else None)
        write_json(directory / "record.json", record)
        print(directory.relative_to(workspace), record["status"], flush=True)
    return record["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="feature name under devlocal/")
    parser.add_argument("objective", nargs="?", help="required on first invocation")
    parser.add_argument("--workspace", type=Path,
                        help="model checkout where Codex runs and evidence is stored")
    parser.add_argument("--rounds", type=int, help="maximum new attempts this invocation")
    parser.add_argument("--paired-config", type=Path, help="JSON configuration for independent paired verification")
    parser.add_argument("--stop-after-round", type=int, help="absolute round cap for paired runs")
    parser.add_argument("--time-limit", type=float, help="paired invocation time budget in seconds")
    parser.add_argument("--miss-limit", type=int, help="consecutive paired rejections before stopping")
    args = parser.parse_intermixed_args()
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.experiment):
        parser.error("use a kebab-case experiment name")
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be positive")
    workspace = (args.workspace or ROOT).resolve()
    if not workspace.is_dir():
        parser.error("--workspace must name an existing checkout")
    if args.paired_config:
        if args.workspace is None:
            parser.error("paired mode requires --workspace pointing to a dedicated checkout")
        from model_opt_paired import run_paired
        try:
            return run_paired(args, workspace)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            parser.exit(1, f"paired optimization: {error}\n")
    if any(value is not None for value in (args.stop_after_round, args.time_limit, args.miss_limit)):
        parser.error("paired limits require --paired-config")
    run = workspace / "devlocal" / args.experiment / "ralph"
    run.mkdir(exist_ok=True, parents=True)
    with (run / "loop.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("this experiment is already running")
        if (run / "paired-state.json").exists():
            parser.error("resume this experiment with its --paired-config")
        objective = run / "objective.txt"
        if objective.exists():
            task = objective.read_text()
            if args.objective is not None and args.objective != task:
                parser.error("use a new experiment name for a different objective")
        elif args.objective:
            task = args.objective
            objective.write_text(task)
        else:
            parser.error("supply an objective to start the experiment")
        write_json(run / "schema.json", schema())
        previous = [int(p.name[6:]) for p in run.glob("round-*") if p.name[6:].isdigit()]
        number = max(previous, default=0) + 1
        count = 0
        while args.rounds is None or count < args.rounds:
            status = attempt(workspace, run, task, run / f"round-{number:04}")
            if status != "continue":
                return 0 if status == "done" else 1
            number += 1
            count += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
