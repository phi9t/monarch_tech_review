"""Build the complete notebook as one portable HTML file using the standard library."""

import ast
import base64
import gzip
import json
import re
from pathlib import Path
from textwrap import dedent

import port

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


def course() -> dict:
    chapters = []
    native = sorted((ROOT / "notebooks").glob("[0-9]*.py"))
    lessons = sorted((HERE / "lessons").glob("[0-9]*.py"))
    assert [p.name for p in native] == [p.name for p in lessons]
    for path, original in zip(lessons, native, strict=True):
        chapters.append(
            {
                "name": path.stem,
                "cells": parse_lesson(path),
                "native": list(native_cells(original)),
            }
        )
    lib = ROOT / "src" / "zorplex_rl"
    return {
        "chapters": chapters,
        "files": {
            "monarch.py": (DOCS / "monarch.py").read_text(),
            "zorplex_rl/__init__.py": (lib / "__init__.py").read_text(),
            "zorplex_rl/task_specs.py": (lib / "task_specs.py").read_text(),
        },
        "license": (ROOT / "third_party/monarch/LICENSE").read_text(),
    }


def build() -> None:
    frontend = port.build()
    compile(frontend, "monarch.py", "exec")
    (DOCS / "monarch.py").write_text(frontend)
    bundle = course()
    payload = json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).encode()
    packed = base64.b64encode(gzip.compress(payload, compresslevel=9, mtime=0)).decode()
    template = (HERE / "index.html").read_text()
    for name in ["styles.css", "kernel.py", "worker.js", "app.js"]:
        template = template.replace("{{" + name + "}}", (HERE / name).read_text())
    (DOCS / "index.html").write_text(template.replace("{{course}}", packed))
    for chapter in bundle["chapters"]:
        name = chapter["name"]
        link = "./index.html#" + name.split("_")[0]
        (DOCS / f"{name}.html").write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">\n'
            f'<meta http-equiv="refresh" content="0;url={link}">\n'
            f'<title>Monarch · {name}</title><a href="{link}">Open notebook</a></html>\n'
        )
    print(f"Built {len(bundle['chapters'])} chapters in {DOCS / 'index.html'}")


if __name__ == "__main__":
    build()
