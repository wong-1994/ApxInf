#!/usr/bin/env python3
"""Check Ascend module, chip and operator directory ownership."""
from pathlib import Path
import re
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
CRATES = ROOT / "crates"
ASCEND = CRATES / "apxinf-ascend"
CHIPS = {"910", "950"}
# Existing composed operators call these explicit, same-chip interfaces.
COMPOSITION = {
    "attention": {"gemm", "fusions"},
    "gemm": {"shape_ops", "fusions"},
    "norm": {"gemm", "fusions"},
    "rope": {"fusions"},
    "pointwise": {"fusions"},
    "fusions": {"attention", "gemm", "norm", "pointwise", "rope"},
}


def rust_source(path):
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)


def check():
    failures = []
    for split_crate in ("apxinf-ascend-ops", "apxinf-ascend-runtime"):
        if (CRATES / split_crate).is_dir():
            failures.append(f"{split_crate}: use modules inside apxinf-ascend")

    manifest = ASCEND / "Cargo.toml"
    data = tomllib.loads(manifest.read_text())
    categories = ("dependencies", "build-dependencies", "dev-dependencies")
    for table in (data, *data.get("target", {}).values()):
        for category in categories:
            for key, value in table.get(category, {}).items():
                spec = value if isinstance(value, dict) else {}
                name = spec.get("package", key)
                if (name.startswith("apxinf-") or spec.get("path")) and name not in {
                    "apxinf-core", "apxinf-cpu",
                }:
                    failures.append(f"{manifest.relative_to(ROOT)}: forbidden dependency {name}")

    runtime = ASCEND / "src" / "runtime"
    rust_ops = ASCEND / "src" / "ops"
    native = ASCEND / "native"
    for module, allowed in ((runtime, {"runtime"}), (rust_ops, {"ops", "runtime"})):
        for path in module.rglob("*.rs"):
            code = rust_source(path)
            root_imports = re.findall(r"\bcrate\s*::\s*(\w+|\{)", code)
            if set(root_imports) - allowed or re.search(r"\bapxinf_ascend\s*::", code):
                failures.append(f"{path.relative_to(ROOT)}: {module.name} may use only {sorted(allowed)}")
            depth = len(path.relative_to(module).parts) - (path.name == "mod.rs")
            if any(len(re.findall(r"\bsuper\b", chain)) > depth
                   for chain in re.findall(r"(?:\bsuper\s*::\s*)+", code)):
                failures.append(f"{path.relative_to(ROOT)}: relative path escapes {module.name}; use an explicit path")
            if re.search(r"#\s*\[\s*path\b|\binclude!\s*\(", code):
                failures.append(f"{path.relative_to(ROOT)}: source must stay in {module.name}")

    for directory, expected in (
        (rust_ops, {"npu910", "npu950"}),
        (native, CHIPS),
    ):
        found = {path.name for path in directory.iterdir() if path.is_dir()}
        if found != expected:
            failures.append(f"{directory.relative_to(ROOT)}: expected {sorted(expected)}, found {sorted(found)}")
    native_headers = {
        path.name for path in native.rglob("*") if path.suffix in {".h", ".hpp"}
    }
    for chip in sorted(CHIPS):
        other = next(iter(CHIPS - {chip}))
        provider = rust_ops / f"npu{chip}"
        categories = {p.name for p in provider.iterdir() if p.is_dir()}
        for path in provider.rglob("*.rs"):
            rel = path.relative_to(provider)
            code = rust_source(path)
            if re.search(rf"\bnpu{other}\b|#\s*\[\s*path\b|\binclude!\s*\(", code):
                failures.append(f"{path.relative_to(ROOT)}: provider source escapes its chip")
            if len(rel.parts) == 1:
                if rel.name not in {"mod.rs", "bf16_support.rs"}:
                    failures.append(f"{path.relative_to(ROOT)}: put operators in a category directory")
                continue
            current = rel.parts[0]
            prefixes = r"(?:\b(?:crate::ops::npu\d+|super(?:::super)*)\s*::\s*)"
            for target in re.findall(prefixes + r"(\w+)\s*::", code):
                if target in categories and target != current and target not in COMPOSITION.get(current, set()):
                    failures.append(f"{path.relative_to(ROOT)}: undeclared composition with {target}")
        for path in (native / chip).rglob("*"):
            if path.suffix not in {".cpp", ".h", ".hpp", ".cmake", ".txt"}:
                continue
            rel = path.relative_to(native / chip)
            code = path.read_text()
            if path.suffix in {".cpp", ".h", ".hpp"}:
                if len(rel.parts) < 2 or rel.parts[0] not in categories:
                    failures.append(f"{path.relative_to(ROOT)}: put native sources in their category")
                for include in re.findall(r'^\s*#\s*include\s*"([^"]+)"', code, flags=re.M):
                    if ".." in Path(include).parts or Path(include).is_absolute() or (
                        Path(include).name in native_headers and not (path.parent / include).is_file()
                    ):
                        failures.append(f"{path.relative_to(ROOT)}: nonlocal native include {include}")
            elif re.search(rf"\b(?:native/)?{other}/|\.\./", code):
                failures.append(f"{path.relative_to(ROOT)}: CMake source escapes its chip")

    for path in (CRATES / "apxinf-model/src/ascend_pi05").rglob("*.rs"):
        if re.search(r"\b(?:apxinf_ascend_runtime|apxinf_ascend_ops)\b|apxinf_ascend\s*::\s*(?:ffi|acl_tensor)\b",
                     path.read_text()):
            failures.append(f"{path.relative_to(ROOT)}: use the model-facing Ascend interface")
    return failures


if __name__ == "__main__":
    violations = check()
    if violations:
        sys.exit("\n".join(violations))
    print("Ascend architecture checks passed")
