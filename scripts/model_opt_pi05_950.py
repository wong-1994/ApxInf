"""Build and verify the PI0.5 BF16 graph workload on Ascend 950."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from model_opt_pi05_910b import BINARY, build

LIBRARY = "libapxinf_950_fusions.so"


def verify(args):
    inputs = args.inputs.resolve()
    compiled = args.compiled.resolve()
    output = args.output.resolve()
    if not (compiled / LIBRARY).is_file():
        raise ValueError(f"missing archived library: {compiled / LIBRARY}")

    files = {
        "--images-u8": inputs / "images_u8.bin",
        "--token-ids-u32le": inputs / "tokens.u32le",
        "--noise-bf16-u16le": inputs / "noise_bf16_u16le.bin",
        "--reference-actions-f32": inputs / "reference-actions.f32",
    }
    for path in files.values():
        if not path.is_file():
            raise ValueError(f"missing fixture: {path}")
    token_count = files["--token-ids-u32le"].stat().st_size
    if not token_count or token_count % 4:
        raise ValueError("tokens.u32le must contain complete nonempty u32 token IDs")
    token_count //= 4
    argv = [
        str(compiled / BINARY), str(args.checkpoint.resolve()),
        "--model-variant", "bf16", "--device", str(args.device), "--image-input", "patches",
        "--token-count", str(token_count), "--warmup", str(args.warmup),
        "--iterations", str(args.iterations), "--max-rel-l2", str(args.max_rel_l2),
        "--max-abs-error", str(args.max_abs_error),
    ]
    for flag, path in files.items():
        argv.extend((flag, str(path)))
    env = dict(os.environ, ASCEND_PROCESS_LOG_PATH=str(output))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(compiled), env.get("LD_LIBRARY_PATH"))))
    raw = subprocess.run(argv, env=env, text=True, stdout=subprocess.PIPE, check=True).stdout
    (output / "benchmark-raw.json").write_text(raw)
    result = json.loads(raw)
    expected = {"model_variant": "bf16", "device": f"Ascend NPU:{args.device}",
                "execution": "graph", "image_input": "patches", "token_count": token_count,
                "iterations": args.iterations, "warmup": args.warmup}
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError(f"unexpected benchmark workload in {output}")
    if not isinstance(result.get("validation"), dict) or type(result["validation"].get("correct")) is not bool:
        raise ValueError(f"missing action correctness result in {output}")
    (output / "benchmark-verified.json").write_text(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build")
    builder.add_argument("workspace", type=Path)
    builder.add_argument("output", type=Path)
    verifier = commands.add_parser("verify")
    verifier.add_argument("--checkpoint", required=True, type=Path)
    verifier.add_argument("--inputs", required=True, type=Path)
    verifier.add_argument("--max-rel-l2", required=True, type=float)
    verifier.add_argument("--max-abs-error", required=True, type=float)
    verifier.add_argument("--device", type=int, default=0)
    verifier.add_argument("--warmup", type=int, default=10)
    verifier.add_argument("--iterations", type=int, default=100)
    verifier.add_argument("compiled", type=Path)
    verifier.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.workspace.resolve(), args.output.resolve(), "ascend-950-fusions", LIBRARY, soc=None)
    else:
        verify(args)


if __name__ == "__main__":
    main()
