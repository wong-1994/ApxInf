# PI0.5 on Ascend 910B

The fastest validated builds for the three-view Ascend 910B4-1 workload use
CANN 9.0.0. Build each feature separately.

| Model variant | Cargo feature | Workflow source | Host-to-host p50 |
| --- | --- | --- | --- |
| `int8_dynamic` | `ascend-910b-selective-int8` | Round 238, `0b1b7c3a` | 30.762 and 30.975 ms |
| `bf16` | `ascend-910b-bf16` | Round 65, published as `87a930c` | 43.019 and 43.169 ms |

The table reports the original workflow source measurements. Each workflow run used batch 1, three 224×224 views, 183 tokens, 10 Euler
steps, 10 warmups and 100 timed graph-mode requests.
INT8 uses the Selective-99 W8A8 recipe with dynamic activation quantization
and a BF16 action expert. Use the checkpoint and fixed action reference for
the selected variant.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
feature=ascend-910b-selective-int8
variant=int8_dynamic
# For BF16, use feature=ascend-910b-bf16 and variant=bf16.
: "${PI05_INPUTS:?Set PI05_INPUTS to the fixture directory for the variant}"
cargo build --locked --release -p apxinf-model --features "$feature" --example pi05_ascend_bench
"${CARGO_TARGET_DIR:-target}/release/examples/pi05_ascend_bench" "$PI05_INPUTS/checkpoint" \
  --device 0 --model-variant "$variant" --token-count 183 --warmup 10 --iterations 100 \
  --image-input patches --images-u8 "$PI05_INPUTS/images_u8.bin" \
  --token-ids-u32le "$PI05_INPUTS/tokens183.bin" \
  --noise-bf16-u16le "$PI05_INPUTS/noise_bf16_u16le.bin" \
  --reference-actions-f32 "$PI05_INPUTS/reference-actions.f32" \
  --max-rel-l2 0.05 --max-abs-error 0.05
```

The checkpoint config determines camera count and denoise steps. The benchmark
times the public host-input to host-output request, including input updates and
action transfer. RGB-to-patch preparation runs before timing in patch-input
mode. Check that the JSON reports `execution == "graph"` and
`validation.correct == true`. The INT8 workflow also requires cosine
similarity of at least 0.999 against its fixed reference.
