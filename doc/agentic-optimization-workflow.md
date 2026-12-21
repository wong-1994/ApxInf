# End-to-end model optimization experiment

## Start from chat

Use the `model-opt-loop` skill to prepare and manage the experiment. On the
execution host, prepare a dedicated detached checkout and confirm the baseline,
fixed inputs, correctness reference, build, verifier and device lock. Save the
request under `devlocal/<experiment>/` in that checkout. Use the paired JSON
fields below and add `objective`, optional `context`, and `harness` set to
`codex`, `claude`, or `dsh`. The chat agent selects its own harness unless
the user requests another. Each CLI uses its own noninteractive authentication.
DSH requires a working headless profile.

```sh
python3 scripts/model_opt.py start pi05-int8 --workspace /work/pi05-int8 \
  --config /work/pi05-int8/devlocal/pi05-int8/request.json --stop-after-round 100
python3 scripts/model_opt.py status pi05-int8 --workspace /work/pi05-int8
python3 scripts/model_opt.py answer pi05-int8 'The fixture is ready.' --workspace /work/pi05-int8
python3 scripts/model_opt.py stop pi05-int8 --workspace /work/pi05-int8
```

The controller runs in the background. `status` reports the retained version
and paths to the current round's events and runner log. `answer` appends a note
and resumes a blocked experiment. `stop` finishes the active round and prevents
the next one from starting. Start the same experiment again to resume it.
`list --workspace /work/pi05-int8` shows the jobs under that checkout.

## Foreground entry point

A Ralph loop starts one fresh agent session at a time in the same checkout.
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

For Thor and Orin CUDA experiments, this checkout includes the
[kernel-wiki](../skills/kernel-wiki/SKILL.md) and
[ncu-report](../skills/ncu-report/SKILL.md) skills. Codex and Claude have
project skill links for both. With a separate experiment checkout or container
launcher, make both complete skill directories and the appropriate project
links available inside the agent's workspace. The launcher must also provide
access to the target GPU and Nsight Compute for profiling on the board.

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
to the selected harness invocation. Preserve the workspace and round paths
inside the launcher so the prompt, schema and result paths resolve. An optional
`executable` overrides the harness command name.
Keep credentials in the environment. The controller records the JSON
configuration in the evidence directory.

Create `devlocal/<experiment>/paired.json` in the experiment checkout. Use
absolute paths in command arguments. The 910B profile below uses the existing
PI0.5 Selective-99 fixtures, including `checkpoint/` and the independent
`reference-actions.f32`. Load the required CANN and compiler environment
in the controller shell before launch.

```json
{
  "build": ["python3", "/control/ApxInf/scripts/model_opt_pi05_ascend.py", "--workload", "/workload/pi05-ascend.json", "build"],
  "verify": ["python3", "/control/ApxInf/scripts/model_opt_pi05_ascend.py", "--workload", "/workload/pi05-ascend.json", "verify"],
  "device_lock": "/path/to/shared/device-build.lock",
  "verify_timeout_seconds": 330
}
```

Write the shared adapter's workload JSON at `/workload/pi05-ascend.json`.
The 910B INT8 experiment used these values:

```json
{
  "hardware": "910b",
  "model_variant": "int8_dynamic",
  "checkpoint": "/fixtures/pi05-int8/checkpoint",
  "images": "/fixtures/pi05-int8/images_u8.bin",
  "tokens": "/fixtures/pi05-int8/tokens183.bin",
  "noise": "/fixtures/pi05-int8/noise_bf16_u16le.bin",
  "reference": "/fixtures/pi05-int8/reference-actions.f32",
  "device": 0,
  "token_count": 183,
  "views": 3,
  "image_resolution": [224, 224],
  "denoise_steps": 10,
  "action_horizon": 50,
  "action_dim": 32,
  "warmup": 10,
  "iterations": 100,
  "min_cosine": 0.999,
  "max_rel_l2": 0.05,
  "max_abs_error": 0.05
}
```

`hardware` selects the Cargo feature and fusion library. `model_variant`
selects the benchmark precision independently. Optional `soc` overrides the
build target. The adapter defaults to device 0, 10 warmups and 100 timed
requests. Without an explicit `token_count`, it counts IDs in the raw u32
token file. Set `min_cosine` to enable the Python action comparison used
by the INT8 experiment. Other workloads can use the benchmark's built-in
relative L2 and absolute error checks.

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

### PI0.5 BF16 on Ascend 950 with DSH

On the 950 host, prepare a clean detached checkout that DSH can edit and
commit in. A dedicated clone keeps Git metadata inside the checkout. When
using a linked worktree, configure the DSH sandbox to allow the Git metadata
it needs. Configure DSH headless authentication on that host and check that
`dsh --profile headless --help` lists JSON output and directory grants.
For the standard DeepSeek route, headless reads `DEEPSEEK_API_KEY` from its
launch environment or DSH dotenv configuration. See the
[DSH headless guide](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/bundle/headless/README.md#credentials).

Load the board's CANN toolchain environment before starting the controller.
Set `APXINF_ASCEND_SOC` to the CANN build target for the installed 950 device
when it differs from the default `Ascend950PR_9589`. Give each checkout
its own Cargo target directory if using an explicit `CARGO_TARGET_DIR`.
Use the same workload format with `hardware: "950"`, `model_variant: "bf16"`
and their corresponding checkpoint, image, token, noise and reference paths.
Use the workload's accepted error bounds. To preserve the BF16 benchmark's
accuracy checks, leave `min_cosine` unset. Set the geometry fields and token
count to the fixed 950 workload when known.

```json
{
  "objective": "Reduce PI0.5 BF16 host-patch to host-action graph p50 on Ascend 950.",
  "harness": "dsh",
  "build": ["python3", "/control/ApxInf/scripts/model_opt_pi05_ascend.py", "--workload", "/workload/pi05-ascend.json", "build"],
  "verify": ["python3", "/control/ApxInf/scripts/model_opt_pi05_ascend.py", "--workload", "/workload/pi05-ascend.json", "verify"],
  "device_lock": "/path/to/shared/device-build.lock"
}
```

Start with the `model_opt.py start` command above, using this request and the
950 checkout. Before committing to a long run, confirm that DSH can complete
a headless task and that the 950 baseline builds and passes the verifier.

For a new experiment, use the shared adapter in both commands. Existing job
records retain their saved command lines. Start a new experiment name when
switching a saved request from the former 910B or 950 script.

### Add a workload verifier

Reuse the model's existing benchmark and correctness test when available.
Pin the checkpoint, representative inputs, precision, timed boundary, warmups,
sample count, reference and thresholds in the workload. Derive thresholds from
the model's reference test or an accepted workload and record their source.

Have the verifier run the archived binary with the supplied fixed inputs and
write `benchmark-verified.json` in the result directory. Write a JSON boolean
at `validation.correct` and a finite positive p50 in milliseconds at
`latency_ms.p50`. Return `correct: false` for an incorrect output so the
controller can reject it. Exit nonzero when the measurement could not run.
Before launching optimization, run the verifier with a known-good baseline
and check that an incorrect output is rejected. The PI0.5 adapter above is a
worked example of build, benchmark invocation and independent output checking.

### Resume and stop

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
