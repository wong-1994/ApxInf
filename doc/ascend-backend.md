# Ascend backend and operators

The three Ascend crates follow a one-way dependency chain.

| Crate | Owns |
| --- | --- |
| `apxinf-ascend-runtime` | CANN linkage, ACL context and streams, device storage, transfers, workspace, and RI capture |
| `apxinf-ascend-ops` | Model-neutral tensor operators, argument contracts, and ACLNN execution |
| `apxinf-ascend` | Model-facing re-exports and the existing portable `Backend` adapter |

Model code consumes `apxinf_ascend::l3`. Only the runtime and operator
implementations use ACLNN descriptors. The existing portable adapter retains
its low-level compatibility path. A new model can use the same typed operators
without modifying another model or inheriting its weight, shape, or graph policy.

## Operator ownership

The public model interface is `apxinf_ascend::l3`. Cargo features select one
native provider at build time. The loader checks the live SoC before loading a
checkpoint for a native build.

- Rust implementations live in `apxinf-ascend-ops/src/ops/npu910/<category>/`
  and `apxinf-ascend-ops/src/ops/npu950/<category>/`.
- Ascend C sources and their implementation headers live in
  `apxinf-ascend-ops/native/910/<category>/` and
  `apxinf-ascend-ops/native/950/<category>/`. Native includes stay local to
  the category. Existing fusions compose declared same-chip Rust interfaces.
- Run `python3 scripts/check_ascend_architecture.py` to check crate dependency
  direction, provider isolation, native source placement and model access.
  The Ascend architecture workflow runs this check on changes to these paths.

## PI0.5 builds

| Cargo feature on `apxinf-model` | Operator implementation | PI0.5 workload |
| --- | --- | --- |
| `ascend` | ACLNN | BF16 and selective INT8 |
| `ascend-910b-bf16` | 910B4-1 packed BF16 kernels | BF16 |
| `ascend-910b-fusions` | 910B native fusions and ACLNN | BF16 and selective INT8 |
| `ascend-950-fusions` | 950 native fusions and ACLNN | Ascend 950 |

The packed 910B BF16 and selective INT8 implementations come from independently
measured source revisions `87a930c` and `984eb455`, respectively. Build them
separately. The BF16 implementation retains load-time packed weights and
precomputed modulation. The selective INT8 implementation preserves BF16
residuals and action inference, with INT8 weights and dynamic activation
quantization on the original projection set.

On the target host, load the CANN environment and build
`cargo build --release -p apxinf-model --features <feature> --example pi05_ascend_bench`.
The [PI0.5 benchmark](pi05-ascend-910b.md) describes the host-request timing
boundary. Compare each variant against its own reference using the same
checkpoint, input files, Euler schedule, warmups and sample count.
