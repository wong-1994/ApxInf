# End-to-end model optimization experiment

A Ralph loop starts one fresh Codex session at a time in the same checkout.
Each session optimizes the requested workload and reports one candidate version.
The agent chooses the approach using the [model-optimize skill](../skills/model-optimize/SKILL.md)
and the project skills that apply to the evidence. The loop handles repetition,
history and accounting.

Give the experiment a name and an objective. The objective can point to the
workload specification for its model, device, baseline, public timing boundary,
fixed inputs, precision, correctness checks and final acceptance test. Give the
agent an observable outcome and leave the optimization strategy open.

For example, if the target checkout contains a workload specification at
`WORKLOAD.md`, launch one round from the repository root:

```sh
python3 scripts/model_opt_loop.py model-latency --rounds 1 \
  'Read WORKLOAD.md. Optimize end-to-end latency from its baseline, preserving the stated workload and correctness contract. Finish when the final revision passes its acceptance test.'
```

To continue with the saved objective, run `python3 scripts/model_opt_loop.py model-latency`.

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
