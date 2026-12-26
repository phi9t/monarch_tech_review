"""Build the complete notebook as one portable HTML file using the standard library."""

import argparse
import ast
import base64
import gzip
import hashlib
import json
import re
import zipfile
from pathlib import Path
from textwrap import dedent

import catalog
import port
import tours
import vaso
from wasm import compile_core

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DOCS = ROOT / "docs"


def parse_lesson(path: Path) -> list[dict]:
    parts = re.split(r"^# %% (.+)$", path.read_text(), flags=re.MULTILINE)
    assert not parts[0].strip()
    cells = []
    for title, body in zip(parts[1::2], parts[2::2]):
        markdown = title == "[markdown]"
        value = ast.literal_eval(body.strip()).strip() if markdown else body.strip()
        if not markdown:
            compile(value, path.name, "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        cells.append({"markdown": markdown, "title": title, "source": value})
    assert cells[0]["markdown"] and cells[0]["source"].startswith("# ")
    assert len(cells) >= 4
    return cells


def native_cells(path: Path):
    """Retain the full native lesson alongside each portable lab, without running it."""
    source = path.read_text()
    lines = source.splitlines()
    for fn in ast.parse(source).body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for statement in fn.body:
            if not isinstance(statement, ast.Expr):
                continue
            call = statement.value
            if (
                isinstance(call, ast.Call)
                and ast.unparse(call.func) == "mo.md"
                and len(call.args) == 1
                and isinstance(call.args[0], ast.Constant)
            ):
                yield {"markdown": True, "source": dedent(call.args[0].value).strip()}
                break
        else:
            end = fn.body[-1]
            last = end.lineno - 1 if isinstance(end, ast.Return) else end.end_lineno
            code = dedent("\n".join(lines[fn.body[0].lineno - 1 : last])).strip()
            if code:
                yield {"markdown": False, "source": code}


GROUPS = {
    "01": "Monarch fundamentals",
    "05": "Async reinforcement learning",
    "09": "Actor programming",
    "13": "Inside Hyperactor",
    "17": "Clusters and operations",
    "21": "Training and inference",
    "26": "Systems in depth",
}
TITLES = {
    "01": "Actors and messages",
    "02": "Interactive jobs",
    "03": "Failures and recovery",
    "04": "Distributed tensors",
    "05": "Rollout scheduling",
    "06": "Worker pools",
    "07": "Weight sync",
    "07b": "RDMA deep dive",
    "08": "Train a policy",
    "09": "Mesh algebra",
    "10": "Futures and streams",
    "11": "Actor lifetime",
    "12": "Concurrency",
    "13": "Python to Rust",
    "14": "Typed mailboxes",
    "15": "Multicast routing",
    "16": "Failure detection",
    "17": "Jobs and bootstrap",
    "18": "SPMD rendezvous",
    "19": "Distributed telemetry",
    "20": "Diagnose a stall",
    "21": "Tensor dispatch",
    "22": "Gradient overlap",
    "23": "GPU sharing",
    "24": "WeightBridge",
    "25": "GRPO gradients",
    "26": "Channels and frames",
    "27": "Build a Rust actor",
    "28": "Observability",
    "29": "Recover a training job",
    "30": "The browser port",
    "31": "Rust in WebAssembly",
    "32": "Tokio in the browser",
    "33": "Process isolation",
    "34": "Worker failure and recovery",
    "35": "NumPy on a mesh",
    "36": "Distributed training",
}


def course(frontend: str) -> dict:
    chapters = []
    native = sorted((ROOT / "notebooks").glob("[0-9]*.py"))
    lessons = sorted((HERE / "lessons").glob("[0-9]*.py"))
    native_by_name = {p.name: p for p in native}
    assert set(native_by_name) <= {p.name for p in lessons}
    assert list(TITLES) == [p.stem.split("_")[0] for p in lessons]
    assert {item[0] for item in tours.READINGS} == {
        p.name.split("_")[0] for p in lessons if p.name not in native_by_name
    }
    for path in lessons:
        key = path.stem.split("_")[0]
        original = native_by_name.get(path.name)
        chapters.append(
            {
                "name": path.stem,
                "cells": parse_lesson(path),
                "title": TITLES[key],
                "group": GROUPS.get(key),
                "tour": original is None,
                "native": list(native_cells(original) if original else tours.tour(key)),
            }
        )
    lib = ROOT / "src" / "zorplex_rl"
    # Pinned pure-Python sources from cloudpickle 3.1.3, including its BSD license.
    archive = HERE / "vendor/cloudpickle.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != (
        "1654f4f18e416447210a63c5c25a135d65a292156aa5fa519dfa4baf7726dddb"
    ):
        raise ValueError("Expected cloudpickle-3.1.3-py3-none-any.whl")
    with zipfile.ZipFile(archive) as vendor:
        codec = {
            k: vendor.read(k).decode() for k in vendor.namelist() if k.endswith(".py")
        }
        license_text = vendor.read(
            "cloudpickle-3.1.3.dist-info/licenses/LICENSE"
        ).decode()
    entries = catalog.index()
    assert all(e.get("chapter", "01") in TITLES for e in entries)
    return {
        "chapters": chapters,
        "catalog": entries,
        "wasm": base64.b64encode(compile_core.checked_bytes()).decode(),
        "files": {
            **codec,
            "monarch_numpy/rows.py": (ROOT / "src/monarch_numpy/rows.py").read_text(),
            "monarch.py": frontend,
            "monarch_ml.py": (HERE / "monarch_ml.py").read_text(),
            "ml_kernel.py": (HERE / "ml_kernel.py").read_text(),
            "zorplex_rl/__init__.py": (lib / "__init__.py").read_text(),
            "zorplex_rl/task_specs.py": (lib / "task_specs.py").read_text(),
        },
        "license": (ROOT / "third_party/monarch/LICENSE").read_text()
        + "\n\n"
        + (HERE / "wasm/THIRD_PARTY.txt").read_text()
        + "\n\ncloudpickle 3.1.3\n"
        + license_text,
    }


def build(
    *, check: bool = False, destination: Path = DOCS, vaso_out: Path | None = None
) -> None:
    """Generate from source, or compare without overwriting a stale checkout."""
    stale = []

    def output(name: str, content: str) -> None:
        path = destination / name
        if not check:
            path.write_text(content)
        elif not path.is_file() or path.read_bytes() != content.encode():
            stale.append(name)

    frontend = port.build()
    compile(frontend, "monarch.py", "exec")
    bundle = course(frontend)
    if vaso_out is not None and (check or destination.resolve() == DOCS.resolve()):
        raise ValueError("Stage local Vaso builds in a separate --destination")
    if not check:
        destination.mkdir(parents=True, exist_ok=True)
    bundle["vaso"] = vaso.manifest(vaso_out, destination)
    payload = json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).encode()
    packed = base64.b64encode(gzip.compress(payload, compresslevel=9, mtime=0)).decode()
    template = (HERE / "index.html").read_text()
    for name in [
        "styles.css",
        "kernel.py",
        "peers.js",
        "processes.js",
        "worker.js",
        "wasm64.js",
        "app.js",
    ]:
        template = template.replace("{{" + name + "}}", (HERE / name).read_text())
    output("monarch.py", frontend)
    if check:
        # CPython versions and zlib builds can produce different gzip headers.
        # Compare the exact surrounding frontend and the uncompressed payload.
        before, after = template.split("{{course}}")
        page = destination / "index.html"
        actual = page.read_bytes().decode() if page.is_file() else ""
        if not actual.startswith(before) or not actual.endswith(after):
            stale.append("index.html (frontend)")
        elif (
            gzip.decompress(
                base64.b64decode(actual[len(before) : -len(after)], validate=True)
            )
            != payload
        ):
            stale.append("index.html (course)")
    else:
        output("index.html", template.replace("{{course}}", packed))
    for chapter in bundle["chapters"]:
        if chapter["tour"]:
            continue  # Legacy links exist only for the original marimo notebooks.
        name = chapter["name"]
        link = "./index.html#" + name.split("_")[0]
        output(
            f"{name}.html",
            '<!doctype html><html lang="en"><meta charset="utf-8">\n'
            f'<meta http-equiv="refresh" content="0;url={link}">\n'
            f'<title>Monarch · {name}</title><a href="{link}">Open notebook</a></html>\n',
        )
    if stale:
        raise ValueError(
            f"Stale generated files {', '.join(stale)}. Run ./scripts/export_html.sh"
        )
    action = "Verified" if check else "Built"
    total = sum(not c["markdown"] for ch in bundle["chapters"] for c in ch["cells"])
    print(
        f"{action} {len(bundle['chapters'])} chapters and {total} cells in {destination / 'index.html'}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the committed outputs without writing to docs/",
    )
    parser.add_argument("--destination", type=Path, default=DOCS)
    parser.add_argument(
        "--vaso-out", type=Path, help="Vaso wasm64/out with all four built archives"
    )
    build(**vars(parser.parse_args()))
