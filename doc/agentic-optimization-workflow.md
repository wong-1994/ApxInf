# End-to-end model optimization experiment

A Ralph loop starts one fresh Codex session at a time in the same checkout.
Each session optimizes the requested workload and reports one candidate version.
The agent chooses the approach using the [model-optimize skill](../skills/model-optimize/SKILL.md)
and the project skills that apply to the evidence. The loop handles repetition,
history and accounting.

Use [paired verification](#paired-verification) when the controller should build
and measure candidates, select the retained commit, and resume from that commit.

Give the experiment a name and an objective. The objective can point to the
workload specification for its model, device, baseline, public timing boundary,
fixed inputs, precision, correctness checks and final acceptance test. Give the
agent an observable outcome and leave the optimization strategy open.

Start the experiment from the repository root with a natural-language objective.
If a workload document already exists, its path can be included in the objective.

```sh
python3 scripts/model_opt_loop.py model-latency \
  'Optimize PI0.5 BF16 end-to-end p50 on the assigned Ascend 910B. Preserve the existing action correctness contract. Confirm an improvement against the starting revision on the same workload.'
```

The runner starts successive rounds automatically. Use the saved records for
later analysis. After an interruption, resume with
`python3 scripts/model_opt_loop.py model-latency`.

Expose relevant skills in the execution environment. Codex can select skills
by description from its skill catalog. For a project-local external skill, a
symlink at `.agents/skills/<name>` can point to its skill directory. This keeps
machine-specific installation paths out of the experiment objective.

Without a round limit the loop continues until the agent reports completion,
an external blocker, or the invocation fails. An explicit relaunch starts a new
round. Use one checkout per active experiment. Codex uses the local CLI
configuration for model, tool permissions and board access.

In the selected model checkout, each invocation writes `devlocal/<experiment>/ralph/round-NNNN/record.json`.
The result identifies the baseline and candidate, their end-to-end measurements
and unit, correctness, evidence and handoff. The runner measures elapsed wall
time around the entire invocation and sums usage from Codex's completed-turn
events. Cached input is included in input tokens. For total model tokens add
input and output. Missing usage is null. For an interrupted or failed invocation
the usage covers only completed turns that emitted counters. Raw events and
stderr are stored alongside the record.

## Paired verification

The Ascend 910B PI0.5 INT8 experiment used two independent samples per revision
in retained, candidate, candidate, retained order. When gains disagree in sign
or their median is within the spread of the two retained samples, take a third
pair in candidate, retained order. Promotion requires every sample to pass
correctness and a positive median gain with a majority of pairs improving.
Round 100 retained `0e6b82c` at 37.538 and 37.638 ms p50.

Run the controller on the benchmark host, from a control checkout with this
script. Pass a clean, detached worktree dedicated to the experiment.
Keep the workload, fixture files and build environment fixed across resumes.
Use an agent sandbox or launcher appropriate to your environment. The agent
needs access to that checkout and its round directory for evidence. With
`agent_prefix`, the controller prepends the configured launcher and arguments
to the existing Codex invocation. Preserve the workspace and round paths
inside the launcher so the prompt, schema and result paths resolve.
Keep credentials in the environment. The controller records the JSON
configuration in the evidence directory.

Create `devlocal/<experiment>/paired.json` in the experiment checkout. Use
absolute paths in command arguments. The 910B profile below uses the existing
PI0.5 Selective-99 fixtures, including `checkpoint/` and the independent
`reference-actions.f32`. Load the required CANN and compiler environment
in the controller shell before launch.

```json
{
  "build": ["python3", "/control/ApxInf/scripts/model_opt_pi05_910b.py", "build"],
  "verify": ["python3", "/control/ApxInf/scripts/model_opt_pi05_910b.py", "verify", "/fixtures/pi05-int8"],
  "device_lock": "/path/to/shared/device-build.lock",
  "verify_timeout_seconds": 330
}
```

```sh
python3 scripts/model_opt_loop.py pi05-int8 \
  --workspace /work/pi05-int8 \
  --paired-config /work/pi05-int8/devlocal/pi05-int8/paired.json \
  --stop-after-round 100 \
  'Optimize PI0.5 Selective-99 on Ascend 910B4-1. Use the fixed three-view, 183-token, Euler10 workload and preserve its independent action gate.'
```

The build command receives the checkout and a fresh artifact directory. It
writes the runnable binary and required libraries there. The verifier receives
an archived build directory and a fresh result directory. It writes
`benchmark-verified.json` with `validation.correct` and
`latency_ms.p50`. The 910B verifier enforces graph mode, the fixed workload,
cosine ≥ 0.999, relative L2 ≤ 0.05 and maximum absolute error ≤ 0.05.
Configure all jobs using the device to acquire the same lock file.

The controller archives the initial build and each assessed candidate with
their commit IDs and artifact checksums. It keeps round commits under
`refs/worktree/apxinf/<experiment>/` and writes the decision and measurements
to `paired-assessment.json`. See `paired-state.json` for the retained commit,
progress and stop reason. Resume with the same command and configuration,
omitting the objective. Completed assessments are reused, and an interrupted
assessment can be rerun from its archived candidate build. If Codex left local
edits during an interruption, preserve them and restore a clean checkout
before resuming.

`--stop-after-round` caps the absolute round number, while `--rounds` caps
new attempts during one invocation. `--time-limit` sets the invocation budget
in seconds. `--miss-limit` stops at a plateau. An optional configuration
field `target_p50_ms` stops when independently measured retained performance
reaches that target. Leave it unset to continue after crossing a milestone
such as 40 ms.
