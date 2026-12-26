"""Run with python -m wasm.compile_core from browser/. No Cargo resolution."""

import json
import os
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

from . import extract_mail, extract_mesh, extract_routing, extract_wire

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = ROOT / "third_party/monarch"
OUTPUT = ROOT / "docs/monarch.wasm"
RECEIPT = HERE / "build.json"


def sources():
    return {
        **extract_mail.generate(UPSTREAM),
        "mesh": extract_mesh.generate(UPSTREAM),
        "routing": extract_routing.generate(UPSTREAM),
        "wire": extract_wire.generate(UPSTREAM),
    }


def inputs(generated):
    files = {
        f"generated_{k}.rs": sha256(v.encode()).hexdigest()
        for k, v in generated.items()
    }
    for path in sorted((HERE / "src").glob("*.rs")):
        files[path.name] = sha256(path.read_bytes()).hexdigest()
    return files


def checked_bytes():
    receipt = json.loads(RECEIPT.read_text())
    binary = OUTPUT.read_bytes()
    if (
        not binary.startswith(b"\0asm\1\0\0\0")
        or receipt["inputs"] != inputs(sources())
        or receipt["wasm"] != sha256(binary).hexdigest()
    ):
        raise ValueError(
            "Stale WebAssembly. Run cd browser && python -m wasm.compile_core"
        )
    return binary


def build():
    generated = sources()
    rustc = os.environ.get("RUSTC", "rustc")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for name, content in generated.items():
            (work / f"generated_{name}.rs").write_text(content)
        env = {**os.environ, "OUT_DIR": temp}
        cmd = [
            rustc,
            "--edition=2021",
            "--crate-name",
            "monarch_browser",
            "src/lib.rs",
            "--remap-path-prefix",
            f"{work}=generated",
        ]

        def run(extra):
            subprocess.run([*cmd, *extra], env=env, cwd=HERE, check=True)

        run(["--test", "-o", str(work / "test")])
        subprocess.run([str(work / "test")], check=True)
        sysroot = os.environ.get("MONARCH_WASM_SYSROOT")
        args = ["--sysroot", sysroot] if sysroot else []
        run(
            [
                *args,
                "--crate-type=cdylib",
                "--target",
                "wasm32-unknown-unknown",
                "-Copt-level=s",
                "-Clto",
                "-Cpanic=abort",
                "-Cstrip=symbols",
                "-Coverflow-checks=yes",
                "-o",
                str(work / "monarch.wasm"),
            ]
        )
        binary = (work / "monarch.wasm").read_bytes()
    report = {
        "compiler": subprocess.check_output([rustc, "--version"], text=True).strip(),
        "inputs": inputs(generated),
        "wasm": sha256(binary).hexdigest(),
    }
    OUTPUT.write_bytes(binary)
    RECEIPT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Compiled {len(binary):,} bytes · {report['wasm']}")


if __name__ == "__main__":
    build()
