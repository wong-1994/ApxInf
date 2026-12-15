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
NATIVE_EXTENSIONS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
# Existing composed operators call these explicit, same-chip interfaces.
COMPOSITION = {
    "attention": {"gemm", "fusions"},
    "gemm": {"shape_ops", "fusions"},
    "norm": {"gemm", "fusions"},
    "rope": {"attention", "fusions", "gemm"},
    "pointwise": {"fusions"},
    "fusions": {"attention", "gemm", "norm", "pointwise", "rope", "shape_ops"},
}


def rust_source(path):
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)


def check_native_sources(rust_ops):
    failures = []
    sources = [path for path in ASCEND.rglob("*") if path.suffix in NATIVE_EXTENSIONS]
    private_headers = {path.name for path in sources if path.suffix.startswith(".h")}
    for path in sources:
        if not path.is_relative_to(rust_ops):
            failures.append(f"{path.relative_to(ROOT)}: native source belongs in an operator directory")
            continue
        rel = path.relative_to(rust_ops)
        if (len(rel.parts) < 4 or rel.parts[0] not in {f"npu{chip}" for chip in CHIPS}
                or rel.parts[2] != "native" or not (rust_ops / rel.parts[0] / rel.parts[1] / "mod.rs").is_file()):
            failures.append(f"{path.relative_to(ROOT)}: expected npu<chip>/<category>/native/")
            continue
        for include in re.findall(r'^\s*#\s*include\s*["<]([^">]+)[">]', path.read_text(), flags=re.M):
            header = Path(include)
            if (header.is_absolute() or ".." in header.parts
                    or (header.name in private_headers and not (path.parent / header).is_file())):
                failures.append(f"{path.relative_to(ROOT)}: nonlocal native include {include}")

    for chip in sorted(CHIPS):
        provider = rust_ops / f"npu{chip}"
        for path in provider.rglob("*"):
            if path.name != "CMakeLists.txt" and path.suffix != ".cmake":
                continue
            code = re.sub(r"#[^\n]*", "", path.read_text())
            if re.search(r'\.\./|\bnpu(?!' + chip + r'\b)\d+/', code):
                failures.append(f"{path.relative_to(ROOT)}: CMake path escapes its chip")
            for name in re.findall(r'[^\s"()]+\.(?:c|cc|cpp|cxx)(?=[\s")]|$)', code):
                source = Path(name.removeprefix("${CMAKE_CURRENT_LIST_DIR}/"))
                if (source.is_absolute() or len(source.parts) < 3 or source.parts[1] != "native"
                        or not (provider / source).is_file()):
                    failures.append(f"{path.relative_to(ROOT)}: CMake source must be chip-local: {name}")
    return failures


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

    expected = {f"npu{chip}" for chip in CHIPS}
    found = {path.name for path in rust_ops.iterdir() if path.is_dir()}
    if found != expected:
        failures.append(f"{rust_ops.relative_to(ROOT)}: expected {sorted(expected)}, found {sorted(found)}")
    if (ASCEND / "native").exists():
        failures.append("crates/apxinf-ascend/native: place native sources with their operators")
    failures.extend(check_native_sources(rust_ops))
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
