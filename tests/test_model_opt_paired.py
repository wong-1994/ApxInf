import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from model_opt_paired import assess


class PairedWorkflowTest(unittest.TestCase):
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
if "round-0002" in str(output) and output.name == "candidate-1":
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


if __name__ == "__main__":
    unittest.main()
