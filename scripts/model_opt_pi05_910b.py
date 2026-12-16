"""Build or independently verify a PI0.5 Selective-99 candidate on Ascend 910B4-1."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess

BINARY = "pi05_ascend_bench"
LIBRARY = "libapxinf_910b_fusions.so"


def build(workspace, output, feature="ascend-910b-fusions", library_name=LIBRARY, soc="Ascend910B4"):
    argv = ["cargo", "build", "--locked", "--release", "-p", "apxinf-model",
            "--features", feature, "--example", BINARY, "--message-format=json"]
    env = dict(os.environ)
    if soc is not None:
        env["APXINF_ASCEND_SOC"] = soc
    env.setdefault("CARGO_TARGET_DIR", str(workspace / "target"))
    build = subprocess.run(argv, cwd=workspace, env=env, text=True, stdout=subprocess.PIPE, check=True)
    (output.parent / f"{output.name}-cargo.jsonl").write_text(build.stdout)
    executable = library = None
    for line in build.stdout.splitlines():
        event = json.loads(line)
        if event["reason"] == "compiler-artifact" and event["target"]["name"] == BINARY:
            executable = event["executable"]
        if event["reason"] == "build-script-executed":
            candidate = Path(event["out_dir"]) / "fusions" / "lib" / library_name
            if candidate.is_file():
                library = candidate
    if executable is None or library is None:
        raise RuntimeError("Cargo did not identify the benchmark and its fusion library")
    shutil.copy2(executable, output / BINARY)
    shutil.copy2(library, output / library_name)


def verify(inputs, compiled, output):
    checkpoint = inputs / "checkpoint"
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("num_inference_steps") != 10 or config.get("image_resolution", [224, 224]) != [224, 224]:
        raise ValueError("expected the fixed Euler10 checkpoint with 224×224 input")
    reference = inputs / "reference-actions.f32"
    actions = output / "actions.f32"
    argv = [str(compiled / BINARY), str(checkpoint), "--device", "0", "--model-variant", "int8_dynamic",
            "--token-count", "183", "--warmup", "10", "--iterations", "100", "--image-input", "patches",
            "--images-u8", str(inputs / "images_u8.bin"), "--token-ids-u32le", str(inputs / "tokens183.bin"),
            "--noise-bf16-u16le", str(inputs / "noise_bf16_u16le.bin"),
            "--dump-actions-f32", str(actions)]
    existing_libs = os.environ.get("LD_LIBRARY_PATH")
    env = dict(os.environ, LD_LIBRARY_PATH=f"{compiled}:{existing_libs}" if existing_libs else str(compiled),
               ASCEND_PROCESS_LOG_PATH=str(output))
    raw = subprocess.run(argv, env=env, text=True, stdout=subprocess.PIPE, check=True).stdout
    (output / "benchmark-raw.json").write_text(raw)
    result = json.loads(raw)
    expected = {"device": "Ascend NPU:0", "execution": "graph", "model_variant": "int8_dynamic",
                "token_count": 183, "iterations": 100, "views": 3, "image_input": "patches",
                "action_horizon": 50, "action_dim": 32}
    if result.get("warmup", 10) != 10 or any(result.get(key) != value for key, value in expected.items()):
        raise ValueError(f"unexpected benchmark workload in {output}")
    actual = struct.unpack("<1600f", actions.read_bytes())
    golden = struct.unpack("<1600f", reference.read_bytes())
    if not all(map(math.isfinite, golden)):
        raise ValueError("reference actions must be finite")
    norm_golden = math.fsum(y * y for y in golden)
    if norm_golden == 0:
        raise ValueError("reference actions must have nonzero norm")
    finite = all(map(math.isfinite, actual))
    validation = {"finite": finite, "correct": False}
    if finite:
        errors = [x - y for x, y in zip(actual, golden)]
        norm_actual = math.fsum(x * x for x in actual)
        cosine = (math.fsum(x * y for x, y in zip(actual, golden))
                  / math.sqrt(norm_actual * norm_golden)) if norm_actual else 0.0
        rel_l2 = math.sqrt(math.fsum(error * error for error in errors) / norm_golden)
        max_abs = max(map(abs, errors))
        validation.update(cosine=cosine, rel_l2=rel_l2, max_abs=max_abs,
                          correct=cosine >= 0.999 and rel_l2 <= 0.05 and max_abs <= 0.05)
    result["validation"] = validation
    (output / "benchmark-verified.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build")
    builder.add_argument("workspace", type=Path)
    builder.add_argument("output", type=Path)
    verifier = commands.add_parser("verify")
    verifier.add_argument("inputs", type=Path)
    verifier.add_argument("compiled", type=Path)
    verifier.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.workspace.resolve(), args.output.resolve())
    else:
        verify(args.inputs.resolve(), args.compiled.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
