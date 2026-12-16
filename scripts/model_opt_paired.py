"""Build, compare, and retain model revisions for the paired optimization loop."""

import contextlib
import fcntl
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time
from uuid import uuid4

from model_opt_loop import attempt, run_command, schema, write_json
from model_opt_harness import executable


def assess(measure):
    """Interleave fresh processes and add a third pair when the first two are noisy."""
    samples = {"retained": [], "candidate": []}

    def measure_order(order):
        for name in order:
            samples[name].append(measure(name, len(samples[name]) + 1))
        return all(value is not None for values in samples.values() for value in values)

    def paired_deltas():
        return [a - b for a, b in zip(samples["retained"], samples["candidate"])]

    if not measure_order(("retained", "candidate", "candidate", "retained")):
        return {"samples": samples, "gain": False, "outcome": "correctness_failed"}

    deltas = paired_deltas()
    spread = abs(samples["retained"][0] - samples["retained"][1])
    if min(deltas) <= 0 <= max(deltas) or abs(statistics.median(deltas)) <= spread:
        if not measure_order(("candidate", "retained")):
            return {"samples": samples, "gain": False, "outcome": "correctness_failed"}
        deltas = paired_deltas()
    gain = statistics.median(deltas)
    return {"samples": samples, "deltas_ms": deltas, "initial_retained_spread_ms": spread,
            "median_gain_ms": gain,
            "gain": gain > 0 and sum(delta > 0 for delta in deltas) > len(deltas) // 2,
            "outcome": "measured"}


def git(workspace, *args):
    return subprocess.check_output(["git", "-C", str(workspace), *args], text=True).strip()


def clean_checkout(workspace):
    if Path(git(workspace, "rev-parse", "--show-toplevel")) != workspace:
        raise ValueError("--workspace must be the root of a dedicated Git checkout")
    if git(workspace, "rev-parse", "--abbrev-ref", "HEAD") != "HEAD":
        raise ValueError("paired mode requires a detached HEAD in the experiment checkout")
    if git(workspace, "status", "--porcelain"):
        raise ValueError("preserve or clear checkout changes before continuing the paired experiment")


@contextlib.contextmanager
def lock(path):
    with path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"lock already held: {path}") from None
        yield


def command(config, name):
    argv = config.get(name)
    if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) or not arg for arg in argv):
        raise ValueError(f"{name} must be a nonempty JSON array of strings")


def budget(deadline, timeout):
    if deadline is None:
        return timeout
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired("paired optimization", 0)
    return remaining if timeout is None else min(remaining, timeout)


def artifacts(directory):
    checksums = {}
    for path in sorted(directory.iterdir()):
        if path.name == "build.json":
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"build artifacts must be regular files: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        checksums[path.name] = digest.hexdigest()
    if not checksums:
        raise ValueError("build command produced no artifacts")
    return checksums


def check_build(compiled, revision):
    manifest = json.loads((compiled / "build.json").read_text())
    if manifest != {"revision": revision, "sha256": artifacts(compiled)}:
        raise ValueError(f"build revision or checksum mismatch in {compiled}")


def archive_build(workspace, directory, argv, revision, deadline):
    manifest = directory / "compiled" / "build.json"
    if manifest.is_file():
        check_build(manifest.parent, revision)
        return
    directory.mkdir(parents=True, exist_ok=True)
    # A fresh output directory keeps incomplete builds available for diagnosis.
    output = directory / f"compiled-{uuid4().hex}"
    output.mkdir()
    with (directory / f"{output.name}.log").open("w") as logs:
        run_command([*argv, str(workspace), str(output)], cwd=workspace, stdin=subprocess.DEVNULL,
                    stdout=logs, stderr=subprocess.STDOUT, timeout=budget(deadline, None))
    clean_checkout(workspace)
    if git(workspace, "rev-parse", "HEAD") != revision:
        raise ValueError("build command changed HEAD")
    write_json(output / "build.json", {"revision": revision, "sha256": artifacts(output)})
    output.rename(directory / "compiled")


def measure_run(argv, compiled, output, run, deadline, timeout):
    output.mkdir()
    with (output / "verifier.log").open("w") as logs:
        run_command([*argv, str(compiled), str(output)], cwd=run, stdin=subprocess.DEVNULL,
                    stdout=logs, stderr=subprocess.STDOUT, timeout=budget(deadline, timeout))
    result = json.loads((output / "benchmark-verified.json").read_text())
    validation = result.get("validation", {})
    if validation.get("correct") is False:
        return None
    p50 = result.get("latency_ms", {}).get("p50")
    if validation.get("correct") is not True or type(p50) not in (float, int) or not math.isfinite(p50) or p50 <= 0:
        raise ValueError(f"invalid verifier output in {output}")
    return p50


def assess_round(workspace, run, directory, record, state, config, deadline):
    clean_checkout(workspace)
    retained = state["best_commit"]
    revision = record["result"]["version"]
    if not revision:
        if git(workspace, "rev-parse", "HEAD") != retained:
            raise ValueError("round changed HEAD without reporting its candidate")
        return False, None
    head = git(workspace, "rev-parse", "HEAD")
    path = directory / "paired-assessment.json"
    if path.exists():
        result = json.loads(path.read_text())
        if (result["retained_commit"], result["candidate_commit"]) != (retained, revision):
            raise ValueError(f"assessment revision mismatch in {directory}")
        if head not in (retained, revision):
            raise ValueError("checkout is neither the retained nor assessed revision")
        return result["gain"], result
    if revision == retained and head == retained:
        return False, None
    if revision != head or git(workspace, "merge-base", retained, head) != retained:
        raise ValueError("candidate must be the full commit ID at HEAD, descended from the retained revision")
    git(workspace, "update-ref", f"refs/worktree/apxinf/{run.parent.name}/{directory.name}", revision)
    archive_build(workspace, directory / "candidate", config["build"], revision, deadline)
    builds = {"retained": run / state["retained_build"] / "compiled",
              "candidate": directory / "candidate" / "compiled"}
    check_build(builds["retained"], retained)
    measurements = directory / f"paired-{uuid4().hex}"
    measurements.mkdir()
    result = assess(lambda name, index: measure_run(
        config["verify"], builds[name], measurements / f"{name}-{index}",
        run, deadline, config.get("verify_timeout_seconds", 330)))
    result.update(candidate_commit=revision, retained_commit=retained,
                  measurements=measurements.name)
    write_json(path, result)
    return result["gain"], result


def validate_paired(args, workspace):
    if any(value is not None and (not math.isfinite(value) or value <= 0)
           for value in (args.rounds, args.stop_after_round, args.time_limit, args.miss_limit)):
        raise ValueError("paired limits must be finite and positive")
    config = json.loads(args.paired_config.read_text())
    if not isinstance(config, dict):
        raise ValueError("paired configuration must be a JSON object")
    for key in ("build", "verify"):
        command(config, key)
    if "agent_prefix" in config:
        command(config, "agent_prefix")
    executable(config.get("harness", "codex"), config)
    if "device_lock" in config and (not isinstance(config["device_lock"], str)
                                    or not Path(config["device_lock"]).is_absolute()):
        raise ValueError("device_lock must be an absolute path")
    for key in ("verify_timeout_seconds", "target_p50_ms"):
        value = config.get(key)
        if key in config and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError(f"{key} must be finite and positive")
    clean_checkout(workspace)
    return config


def run_paired(args, workspace, *, stop_requested=None):
    config = validate_paired(args, workspace)
    run = workspace / "devlocal" / args.experiment / "ralph"
    run.mkdir(exist_ok=True, parents=True)
    with contextlib.ExitStack() as stack:
        stack.enter_context(lock(run / "loop.lock"))
        if "device_lock" in config:
            stack.enter_context(lock(Path(config["device_lock"]).resolve()))
        return paired_loop(args, workspace, run, config, stop_requested)


def paired_loop(args, workspace, run, config, stop_requested):
    path = run / "paired-state.json"
    if path.is_file():
        state = json.loads(path.read_text())
        if state["config"] != config or (args.objective is not None and state["objective"] != args.objective):
            raise ValueError("use a new experiment name to change the paired workload or objective")
    else:
        if (run / "objective.txt").exists() or any(run.glob("round-*")):
            raise ValueError("use a new experiment name for paired mode")
        if not args.objective:
            raise ValueError("supply an objective to start the experiment")
        baseline = git(workspace, "rev-parse", "HEAD")
        state = {"config": config, "objective": args.objective, "status": "starting",
                 "baseline_commit": baseline, "best_commit": baseline, "best_round": None,
                 "best_p50_ms": None, "retained_build": "baseline", "misses": 0,
                 "completed_rounds": 0, "next_round": 1, "active_round": None}
        write_json(path, state)
    if state["status"] == "done":
        return 0

    deadline = None if args.time_limit is None else time.monotonic() + args.time_limit
    write_json(run / "schema.json", schema())
    started = 0

    def save(status, detail=None):
        state.update(status=status, detail=detail)
        write_json(path, state)

    try:
        if state["active_round"] is None:
            head = git(workspace, "rev-parse", "HEAD")
            previous = run / f"round-{state['next_round'] - 1:04}" / "paired-assessment.json"
            allowed = {state["best_commit"]}
            if previous.is_file():
                allowed.add(json.loads(previous.read_text())["candidate_commit"])
            if head not in allowed:
                raise ValueError("checkout moved away from the experiment revisions")
            git(workspace, "checkout", "--detach", state["best_commit"])
        archive_build(workspace, run / "baseline", config["build"],
                      state["baseline_commit"], deadline)
        while True:
            number = state["active_round"] or state["next_round"]
            directory = run / f"round-{number:04}"
            if state["active_round"] is None:
                if stop_requested is not None and stop_requested.exists():
                    save("stopped")
                    return 0
                target = config.get("target_p50_ms")
                if (target is not None and state["best_p50_ms"] is not None
                        and state["best_p50_ms"] <= target):
                    save("done")
                    return 0
                if args.miss_limit is not None and state["misses"] >= args.miss_limit:
                    save("plateau")
                    return 0
                if args.stop_after_round is not None and number > args.stop_after_round:
                    save("round_limit")
                    return 0
                if args.rounds is not None and started >= args.rounds:
                    save("invocation_round_limit")
                    return 0
                timeout = budget(deadline, None)
                state.update(active_round=number, next_round=number + 1)
                save("running")
                instructions = (
                    f"The independently retained revision is {state['best_commit']}. "
                    "Use prior paired-assessment.json files as measurement evidence. "
                    "Probe the end-to-end hotspot before committing a candidate. "
                    "Leave the dedicated checkout clean and detached at the candidate and report its full commit ID. "
                    "The controller rebuilds and verifies both versions. "
                    "If you have no candidate, leave HEAD at the retained revision and report a null version."
                )
                notes = run / "operator.txt"
                if notes.is_file():
                    instructions += "\nOperator notes:\n" + notes.read_text()
                attempt(workspace, run, state["objective"], directory, instructions=instructions,
                        timeout=timeout, settings=config)
                started += 1

            record_path = directory / "record.json"
            record = json.loads(record_path.read_text()) if record_path.is_file() else {"status": "interrupted"}
            if record["status"] not in {"continue", "done"}:
                clean_checkout(workspace)
                head = git(workspace, "rev-parse", "HEAD")
                git(workspace, "update-ref", f"refs/worktree/apxinf/{run.parent.name}/{directory.name}", head)
                git(workspace, "checkout", "--detach", state["best_commit"])
                state["active_round"] = None
                save(record["status"], record.get("error") or record.get("result"))
                return 1

            gain, result = assess_round(workspace, run, directory, record, state, config, deadline)
            if gain:
                state.update(best_commit=result["candidate_commit"], best_round=number,
                             best_p50_ms=statistics.median(result["samples"]["candidate"]),
                             retained_build=str((directory / "candidate").relative_to(run)), misses=0)
            else:
                if result is not None or record["result"]["correctness"] == "fail":
                    state["misses"] += 1
                if result and result["outcome"] == "measured":
                    state["best_p50_ms"] = statistics.median(result["samples"]["retained"])
            state["completed_rounds"] += 1
            state["active_round"] = None
            save("running")
            git(workspace, "checkout", "--detach", state["best_commit"])
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
        save("interrupted" if isinstance(error, KeyboardInterrupt) else "timeout", str(error))
        return 1
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        save("error", str(error))
        raise
