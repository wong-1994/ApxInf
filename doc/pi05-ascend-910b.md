# PI0.5 BF16 on Ascend 910B

The workflow experiment uses the BF16 model and ACLNN execution path from
`15167ca7`, with compatibility changes for the current shared Rust APIs
and the benchmark harness from the December 8 experiment.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cargo build --release -p apxinf-model --features ascend --example pi05_ascend_bench
target/release/examples/pi05_ascend_bench /path/to/checkpoint \
  --model-variant bf16 --token-count 183 --warmup 10 --iterations 100 \
  --image-input patches --images-u8 /path/to/images_u8.bin \
  --token-ids-u32le /path/to/tokens183.bin \
  --noise-bf16-u16le /path/to/noise_bf16_u16le.bin
```

The checkpoint config determines camera count and denoise steps. The benchmark
times the public host-input to host-output request, including input updates and
action transfer. [Integration demo](ascend-910b-demo.md) records measurements
from the separately optimized branch.
