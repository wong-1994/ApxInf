---
name: model-optimize
description: Optimize an ApxInf model end to end and verify the final source revision against the workload’s performance and correctness criteria.
---

Use the experiment objective, existing benchmark and any supplied workload specification to identify the starting version, measurement boundary, fixed inputs, precision, correctness reference and completion criteria. Resolve the reference and tolerances from the matching workload’s tests or prior validated configuration, and record their source before comparing candidates. When no tolerance is defined, exact agreement with a reproducible reference can establish parity. Escalate a proposed relaxation only if needed. Choose changes using source, measurements and relevant skills available in the execution environment.

For each candidate, save the rationale, revision or reproducible patch, build details and assessment evidence, including failures. Compare versions under the same workload and preserve the best verified version.

In a Ralph loop, read the previous records and inspect the checkout before continuing. Report one candidate per round for cost accounting. Continue after a rejection or an intermediate improvement. Report done when the exact final revision satisfies the experiment’s acceptance criteria. If progress requires an unavailable dependency, report blocked and identify it.

When the controller supplies a retained revision, read its latest paired assessment and begin from that revision. Probe the current hotspot with short measurements before committing a full-model candidate. Record tested mechanisms, measurements and a next lead. Reassess the hotspot when successive probes give no gain.
