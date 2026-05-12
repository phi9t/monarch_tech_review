#!/usr/bin/env python3
"""Overlay MONARCH_RUST_THREADS wiring into Monarch third_party/monarch/setup.py.

Idempotent: no-op when already applied. String-based replacement (no brittle line numbers).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

OLD_MARKER = 'rustflags = ["-Zthreads=16", "--cfg=tracing_unstable"]'
NEW_BLOCK = """rust_threads = os.environ.get("MONARCH_RUST_THREADS", "16")
rustflags = [f"-Zthreads={rust_threads}", "--cfg=tracing_unstable"]"""
APPLIED_SNIPPET = "MONARCH_RUST_THREADS"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("setup_py", type=Path)
    args = p.parse_args()
    path = args.setup_py.expanduser().resolve()
    text = path.read_text(encoding="utf-8")
    if APPLIED_SNIPPET in text and OLD_MARKER not in text:
        print(f"already applied ({path})", file=sys.stderr)
        return
    if OLD_MARKER not in text:
        print(
            f"error: expected line missing in {path}:\n  {OLD_MARKER}",
            file=sys.stderr,
        )
        print(
            "hint: different Monarch revision; compare setup.py Rust flags block.",
            file=sys.stderr,
        )
        sys.exit(2)
    path.write_text(text.replace(OLD_MARKER, NEW_BLOCK, 1), encoding="utf-8")
    print(f"wrote MONARCH_RUST_THREADS overlay ({path})", file=sys.stderr)


if __name__ == "__main__":
    main()
