import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from model_opt_paired import assess
from model_opt_loop import attempt, schema
import model_opt_pi05_ascend as pi05_ascend


class PairedWorkflowTest(unittest.TestCase):
    def test_ascend_workload_selects_hardware_precision_and_action_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "inputs"
            inputs.mkdir()
            for name in ("images", "noise"):
                (inputs / name).touch()
            (inputs / "tokens").write_bytes(bytes(8))
            (inputs / "reference").write_bytes(bytes.fromhex("0000803f00000000"))
            workload = {"checkpoint": str(root / "checkpoint"), "device": 1,
                        "max_rel_l2": 0.05, "max_abs_error": 0.05,
                        **{name: str(inputs / name) for name in ("images", "tokens", "noise", "reference")}}
            config = root / "workload.json"
            for hardware, variant, feature, library in (
                ("910b", "bf16", "ascend-910b-bf16", None),
                ("950", "bf16", "ascend-950-bf16", "libapxinf_950_bf16_kernels.so"),
                ("910b", "int8_dynamic", "ascend-910b-selective-int8", "libapxinf_910b_selective_int8_kernels.so"),
            ):
                with self.subTest(hardware=hardware):
                    case = f"{hardware}-{variant}"
                    compiled, output = root / case, root / (case + "-output")
                    compiled.mkdir()
                    output.mkdir()
                    settings = dict(workload, hardware=hardware, model_variant=variant)
                    if variant == "int8_dynamic":
                        settings["min_cosine"] = 0.999
                    config.write_text(json.dumps(settings))
                    settings = pi05_ascend.load_workload(config)

                    generated = root / (case + "-cargo")
                    lib_dir = generated / "fusions/lib"
                    lib_dir.mkdir(parents=True)
                    if library is not None:
                        (lib_dir / library).touch()
                    binary = generated / pi05_ascend.BINARY
                    binary.touch()
                    events = [
                        {"reason": "compiler-artifact", "target": {"name": pi05_ascend.BINARY},
                         "executable": str(binary)},
                        {"reason": "build-script-executed", "out_dir": str(generated)},
                    ]
                    output_text = "\n".join(map(json.dumps, events))
                    with patch.dict(os.environ, {}, clear=True), patch.object(
                        pi05_ascend.subprocess, "run",
                        return_value=subprocess.CompletedProcess([], 0, output_text),
                    ) as run:
                        pi05_ascend.build(settings, root, compiled)
                    command = run.call_args.args[0]
                    self.assertEqual(command[command.index("--features") + 1], feature)
                    self.assertEqual(
                        {path.name for path in compiled.iterdir()},
                        {pi05_ascend.BINARY, library} if library else {pi05_ascend.BINARY},
                    )

                    result = {"model_variant": variant, "device": "Ascend NPU:1", "execution": "graph",
                              "image_input": "patches", "token_count": 2, "iterations": 100, "warmup": 10,
                              "action_horizon": 1, "action_dim": 2, "validation": {"correct": False},
                              "latency_ms": {"p50": 31.6}}

                    def benchmark(argv, **kwargs):
                        if "--dump-actions-f32" in argv:
                            Path(argv[argv.index("--dump-actions-f32") + 1]).write_bytes(
                                (inputs / "reference").read_bytes())
                        return subprocess.CompletedProcess([], 0, json.dumps(result))

                    with patch.object(pi05_ascend.subprocess, "run", side_effect=benchmark) as run:
                        pi05_ascend.verify(settings, compiled, output)
                    measured = json.loads((output / "benchmark-verified.json").read_text())
                    self.assertEqual(measured["validation"]["correct"], variant == "int8_dynamic")
                    command = run.call_args.args[0]
                    self.assertEqual(command[command.index("--token-count") + 1], "2")
                    self.assertEqual(command[command.index("--model-variant") + 1], variant)
                    self.assertEqual(run.call_args.kwargs["env"]["LD_LIBRARY_PATH"].split(os.pathsep)[0],
                                     str(compiled))

    def test_round_uses_selected_harness_and_normalizes_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            run = workspace / "run"
            run.mkdir()
            (run / "schema.json").write_text(json.dumps(schema()))
            launcher = workspace / "launcher.py"
            launcher.write_text("""import json
from pathlib import Path
import sys

harness, *flags = sys.argv[1:]
prompt = sys.stdin.read()
result = dict(decision="continue", version=None, baseline_version=None, metric_and_unit=None,
              baseline=None, candidate=None, correctness="unmeasured", evidence="", handoff="next")
if harness == "codex":
    assert flags[0] == "exec" and "--output-schema" in flags
    Path(flags[flags.index("-o") + 1]).write_text(json.dumps(result))
    event = dict(type="turn.completed")
elif harness == "claude":
    assert "--print" in flags and "--json-schema" in flags
    event = dict(type="result", subtype="success", structured_output=result)
else:
    assert flags[:2] == ["--profile", "headless"]
    assert "Return exactly one JSON object with this schema" in prompt
    print(json.dumps(dict(type="text", text="Intermediate output to ignore")))
    event = dict(type="status", phase="step_end")
event["usage"] = {"input_tokens": 7}
print(json.dumps(event))
if harness == "dsh":
    print(json.dumps(dict(type="final", reason={"kind": "completed"}, text=json.dumps(result))))
""")
            for harness in ("codex", "claude", "dsh"):
                with self.subTest(harness=harness):
                    target = run / harness
                    status = attempt(workspace, run, "verify launch", target, settings={
                        "harness": harness, "agent_prefix": [sys.executable, str(launcher)]
                    })
                    self.assertEqual(status, "continue")
                    record = json.loads((target / "record.json").read_text())
                    self.assertEqual(record["harness"], harness)
                    self.assertEqual(record["result"]["handoff"], "next")
                    self.assertEqual(record["usage"], {"input_tokens": 7})

    def test_round_100_decision(self):
        measurements = iter([39.592546, 37.538386, 37.637624, 40.119791])
        order = []

        def measure(name, index):
            order.append((name, index))
            return next(measurements)

        result = assess(measure)
        self.assertEqual(order, [("retained", 1), ("candidate", 1), ("candidate", 2), ("retained", 2)])
        self.assertTrue(result["gain"])
        self.assertAlmostEqual(result["median_gain_ms"], 2.2681635)

    def test_noisy_pair_and_failed_correctness(self):
        measurements = iter([40, 39, 45, 43, 38, 41])
        result = assess(lambda *_: next(measurements))
        self.assertEqual(result["deltas_ms"], [1, -2, 3])
        self.assertTrue(result["gain"])
        measurements = iter([40, None, 38, 39])
        self.assertEqual(assess(lambda *_: next(measurements))["outcome"], "correctness_failed")

    def test_cli_rejects_candidate_restores_and_resumes_at_retained_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "checkout"
            workspace.mkdir()

            def git(*args):
                return subprocess.check_output(["git", *args], cwd=workspace, text=True,
                                               stderr=subprocess.DEVNULL).strip()

            git("init")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.com")
            (workspace / ".gitignore").write_text("/devlocal/\n")
            (workspace / "score").write_text("40")
            git("add", ".")
            git("commit", "-m", "baseline")
            git("checkout", "--detach")
            baseline = git("rev-parse", "HEAD")
            agent = root / "codex"
            agent.write_text(f"""#!{sys.executable}
import json
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[sys.argv.index("-o") + 1])
number = int(out.parent.name.split("-")[-1])
current = float(Path("score").read_text())
assert current == 40
prompt = sys.stdin.read()
experiment = out.parents[2].name
if experiment == "blocked-test" and number == 1:
    out.write_text(json.dumps(dict(decision="blocked", version=None, baseline_version=None,
        metric_and_unit=None, baseline=None, candidate=None, correctness="unmeasured",
        evidence="waiting", handoff="provide fixture")))
    raise SystemExit(0)
if experiment == "blocked-test":
    assert "fixture ready" in prompt
if experiment == "stop-test":
    import time
    (out.parent / "agent-ready").touch()
    while not (out.parents[2] / "stop").exists():
        time.sleep(.02)
score = 45 if number == 1 else 38
Path("score").write_text(str(score))
subprocess.run(["git", "commit", "-am", "candidate"], check=True)
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
out.write_text(json.dumps(dict(decision="done", version=head, baseline_version=None,
    metric_and_unit="p50 ms", baseline=current, candidate=1,
    correctness="pass", evidence="agent's claim", handoff="next")))
""")
            agent.chmod(0o755)
            config = root / "config.json"
            verifier = root / "verify.py"
            verifier.write_text("""from pathlib import Path
import json
import sys

compiled, output = map(Path, sys.argv[1:])
if "paired-test" in output.parts and "round-0002" in str(output) and output.name == "candidate-1":
    marker = output.parents[1] / "verifier-interrupted"
    if not marker.exists():
        marker.touch()
        raise SystemExit(1)
score = float((compiled / "score").read_text())
(output / "benchmark-verified.json").write_text(
    json.dumps(dict(validation=dict(correct=True), latency_ms=dict(p50=score))))
""")
            config.write_text(json.dumps({
                "build": [sys.executable, "-c",
                          "from pathlib import Path; import sys; (Path(sys.argv[2]) / 'score').write_text(Path('score').read_text())"],
                "verify": [sys.executable, str(verifier)],
            }))
            cli = [sys.executable, str(SCRIPTS / "model_opt_loop.py"), "paired-test",
                   "--workspace", str(workspace), "--paired-config", str(config)]
            env = dict(os.environ, PATH=f"{root}{os.pathsep}{os.environ['PATH']}")

            def run(*args):
                subprocess.run([*cli, *args], env=env, check=True, capture_output=True, text=True)

            evidence = workspace / "devlocal/paired-test/ralph"
            run("optimize test score", "--stop-after-round", "1")
            self.assertEqual(git("rev-parse", "HEAD"), baseline)
            self.assertEqual(json.loads((evidence / "paired-state.json").read_text())["status"], "round_limit")
            with self.assertRaises(subprocess.CalledProcessError):
                run("--stop-after-round", "2")
            interrupted = json.loads((evidence / "paired-state.json").read_text())
            self.assertEqual(interrupted["active_round"], 2)
            self.assertEqual(interrupted["best_commit"], baseline)
            candidate_dir = evidence / "round-0002/candidate"
            archived = (candidate_dir / "compiled/build.json").stat().st_mtime_ns
            run("--stop-after-round", "2")
            state = json.loads((evidence / "paired-state.json").read_text())
            self.assertEqual(state["next_round"], 3)
            self.assertEqual(state["best_round"], 2)
            self.assertEqual(state["best_p50_ms"], 38)
            self.assertEqual((candidate_dir / "compiled/build.json").stat().st_mtime_ns, archived)
            self.assertEqual(git("rev-parse", "HEAD"), state["best_commit"])
            self.assertEqual(git("status", "--porcelain"), "")

            manager = [sys.executable, str(SCRIPTS / "model_opt.py")]
            request = json.loads(config.read_text())
            request["objective"] = "keep the retained baseline"
            request["harness"] = "codex"
            config.write_text(json.dumps(request))
            git("checkout", "--detach", baseline)

            def manage(action, *args, experiment="chat-test"):
                order = [action, "--workspace", str(workspace)]
                if action != "list":
                    order.append(experiment)
                output = subprocess.check_output([*manager, *order, *args], env=env, text=True)
                return json.loads(output)

            def wait_for_job(experiment):
                deadline = time.monotonic() + 10
                while (status := manage("status", experiment=experiment))["state"] in {"running", "stopping"}:
                    self.assertLess(time.monotonic(), deadline, status)
                    time.sleep(.03)
                return status

            self.assertEqual(manage("start", "--config", str(config), "--rounds", "1")["harness"], "codex")
            status = wait_for_job("chat-test")
            self.assertEqual(status["state"], "invocation_round_limit", status)
            self.assertEqual(status["completed_rounds"], 1)
            self.assertEqual(status["best_commit"], baseline)
            self.assertEqual(manage("list")[0]["experiment"], "chat-test")

            manage("start", "--config", str(config), "--rounds", "2", experiment="stop-test")
            ready = workspace / "devlocal/stop-test/ralph/round-0001/agent-ready"
            deadline = time.monotonic() + 10
            while not ready.exists():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.02)
            manage("stop", experiment="stop-test")
            status = wait_for_job("stop-test")
            self.assertEqual(status["state"], "stopped", status)
            self.assertEqual(status["completed_rounds"], 1)
            self.assertEqual(status["best_commit"], baseline)

            manage("start", "--config", str(config), "--rounds", "1", experiment="blocked-test")
            status = wait_for_job("blocked-test")
            self.assertEqual(status["state"], "blocked", status)
            manage("answer", "fixture ready", experiment="blocked-test")
            status = wait_for_job("blocked-test")
            self.assertEqual(status["state"], "invocation_round_limit", status)
            self.assertEqual(status["completed_rounds"], 1)
            self.assertEqual(status["best_round"], 2)


if __name__ == "__main__":
    unittest.main()
