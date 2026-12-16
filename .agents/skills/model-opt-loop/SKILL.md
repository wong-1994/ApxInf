---
name: model-opt-loop
description: Start a continuous model optimization experiment from chat, check progress, answer a blocked round, or stop the experiment.
---

For a request to run or manage an experiment, read the [workflow guide](../../../doc/agentic-optimization-workflow.md). For a prompt assigning you one round, run that round and report its result to the controller.

For a new experiment, find the baseline, fixed workload, benchmark and correctness criteria in the project's existing docs, tests and lab configuration. Prepare the dedicated detached checkout on the execution host and confirm the build command, verifier and shared device lock there. Ask the operator only for required details that remain unresolved.

Set the request's `harness` to the current client (`codex`, `claude`, or `dsh`) unless the user selects another. If the client cannot be identified, resolve the harness before launch. Keep harness authentication in the execution environment.

Write the request under `devlocal/<experiment>/` and use `scripts/model_opt.py start` as described in the guide. Report the experiment ID, execution host, checkout and current state. Use the same checkout for `status`, `answer` and `stop`.
