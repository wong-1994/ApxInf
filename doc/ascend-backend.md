# Ascend backend and operators

`apxinf-ascend` owns the Ascend backend. Its model-facing interface is
`apxinf_ascend::l3`. Internal dependencies are one-way:

```text
model → l3 → ops → runtime
          └──────→ runtime
```

| Module | Owns |
| --- | --- |
| `src/runtime/` | CANN linkage interfaces, ACL context and streams, storage, transfers, workspaces and RI capture |
| `src/ops/` | Model-neutral tensor operations, argument validation and provider calls |
| `src/l3/` | Public operator and execution interfaces |

Runtime code can only refer to its own modules within this crate. Operators
can use their own modules and runtime. Relative paths stay inside their
module tree. The portable `AscendBackend` adapter retains its existing
compatibility path.

## Operator ownership

Cargo features select the provider at build time. The selected native build
checks the live SoC. Model composition uses the common L3 semantics where
supported, with shape and numerical requirements expressed in the arguments.
Chip-specific packing, fusion, alignment and kernel selection stay in the
provider. A missing provider is reported explicitly.

- Rust provider code lives in `src/ops/npu910/<category>/` and
  `src/ops/npu950/<category>/`.
- `native/910/<category>/` and `native/950/<category>/` contain compiled
  Ascend C/C++ sources and their headers. The crate's `build.rs` invokes
  CMake for the selected provider and links CANN. Rust `native.rs` files
  in operator categories contain or resolve FFI declarations for that category.
  An ACLNN-only operator can use CANN without adding a native source file.
- Native includes stay local to the category. Composed Rust operators use
  declared same-chip dependencies. `scripts/check_ascend_architecture.py` checks
  these rules, the internal module dependency direction and model access.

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
