"""Run python -m wasm.compile_core from browser/ to rebuild the Rust library."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

from . import (
    extract_duplex,
    extract_health,
    extract_identity,
    extract_mail,
    extract_mesh,
    extract_routing,
    extract_wire,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = ROOT / "third_party/monarch"
OUTPUT = ROOT / "docs/monarch.wasm"
RECEIPT = HERE / "build.json"
TARGET = "wasm32-unknown-unknown"


def sources():
    return {
        **extract_mail.generate(UPSTREAM),
        "health": extract_health.generate(UPSTREAM),
        "identity": extract_identity.generate(UPSTREAM),
        "mesh": extract_mesh.generate(UPSTREAM),
        "routing": extract_routing.generate(UPSTREAM),
        "wire": extract_wire.generate(UPSTREAM),
        "duplex": extract_duplex.generate(UPSTREAM),
    }


def inputs():
    files = {
        f"generated_{k}.rs": sha256(v.encode()).hexdigest()
        for k, v in sources().items()
    }
    paths = [
        HERE / f for f in ("build.rs", "Cargo.toml", "Cargo.lock", "compile_core.py")
    ]
    for path in paths + sorted((HERE / "src").glob("*.rs")):
        files[path.name] = sha256(path.read_bytes()).hexdigest()
    return files


def checked_bytes():
    receipt = json.loads(RECEIPT.read_text())
    binary = OUTPUT.read_bytes()
    if (
        not binary.startswith(b"\0asm\1\0\0\0")
        or receipt["inputs"] != inputs()
        or receipt["wasm"] != sha256(binary).hexdigest()
    ):
        raise ValueError(
            "Stale WebAssembly. Run cd browser && python -m wasm.compile_core"
        )
    return binary


def build():
    rustc = os.environ.get("RUSTC", "rustc")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        env = {
            **os.environ,
            "MONARCH_PYTHON": sys.executable,
            "CARGO_TARGET_DIR": str(work),
        }
        cargo_home = Path(env.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
        flags = [
            f"--remap-path-prefix={work}=build",
            f"--remap-path-prefix={HERE}=monarch_browser",
            f"--remap-path-prefix={cargo_home}=cargo",
        ]
        if sysroot := env.get("MONARCH_WASM_SYSROOT"):
            flags.append(f"--sysroot={Path(sysroot).resolve()}")
        subprocess.run(
            ["cargo", "test", "--lib", "--locked"], env=env, cwd=HERE, check=True
        )
        env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
        subprocess.run(
            ["cargo", "build", "--release", "--locked", "--target", TARGET],
            env=env,
            cwd=HERE,
            check=True,
        )
        binary = (work / TARGET / "release/monarch_browser.wasm").read_bytes()
    report = {
        "compiler": subprocess.check_output([rustc, "--version"], text=True).strip(),
        "inputs": inputs(),
        "wasm": sha256(binary).hexdigest(),
    }
    OUTPUT.write_bytes(binary)
    RECEIPT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Compiled {len(binary):,} bytes · {report['wasm']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--emit", type=Path, help="Generate Rust source files for Cargo"
    )
    args = parser.parse_args()
    if args.emit is not None:
        for name, content in sources().items():
            (args.emit / f"generated_{name}.rs").write_text(content)
    else:
        build()
