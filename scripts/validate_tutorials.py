#!/usr/bin/env python
"""Validate Monarch tutorial notebooks in batch and interactive modes."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from monarch_utils.tutorials import iter_tutorial_notebooks

REPO_ROOT = Path(__file__).resolve().parents[1]
ZEPHYR_RUNNER = REPO_ROOT / "scripts" / "zephyr_uv_run.sh"


@dataclass(frozen=True)
class ValidationResult:
    returncode: int
    failures: list[str]


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def uv_command() -> str:
    uv = shutil.which("uv")
    if uv is not None:
        return uv
    local_uv = Path.home() / ".local" / "bin" / "uv"
    if local_uv.exists():
        return str(local_uv)
    return "uv"


def port_is_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def allocate_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def default_runner() -> list[str]:
    if os.environ.get("VIRTUAL_ENV"):
        if module_available("torch"):
            return [sys.executable, "-m"]
        return ["env", "-u", "VIRTUAL_ENV", uv_command(), "run"]
    if ZEPHYR_RUNNER.exists() and Path("/opt/spack_store/view/bin/python").exists():
        return [str(ZEPHYR_RUNNER)]
    return [uv_command(), "run"]


def export_tutorials(
    *,
    notebooks: Sequence[Path],
    output_dir: Path,
    runner: Sequence[str],
    timeout_seconds: int,
) -> ValidationResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MARIMO_NOTEBOOK_EXPORT"] = "1"
    env.setdefault("HF_HUB_OFFLINE", "0")
    env.setdefault("TRANSFORMERS_OFFLINE", "0")

    failures: list[str] = []
    for notebook in notebooks:
        output_file = output_dir / f"{notebook.stem}.html"
        cmd = [
            *runner,
            "marimo",
            "export",
            "html",
            str(notebook),
            "-o",
            str(output_file),
            "--include-code",
            "-f",
        ]
        print(f"exporting {notebook} -> {output_file}", flush=True)
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            failures.append(notebook.name)
            print(
                f"{notebook.name}: export timed out after {timeout_seconds}s",
                file=sys.stderr,
            )
            if exc.output:
                print(exc.output, end="" if str(exc.output).endswith("\n") else "\n")
            if exc.stderr:
                print(
                    exc.stderr,
                    end="" if str(exc.stderr).endswith("\n") else "\n",
                    file=sys.stderr,
                )
            continue
        if proc.returncode != 0:
            failures.append(notebook.name)
            print(proc.stdout, end="")
            print(proc.stderr, end="", file=sys.stderr)

    return ValidationResult(returncode=1 if failures else 0, failures=failures)


def wait_for_http(url: str, timeout_seconds: float) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                body = response.read(4096).decode("utf-8", errors="ignore").lower()
                if response.status == 200 and "marimo" in body:
                    return
        except (OSError, urllib.error.URLError) as exc:
            last_error = exc
        time.sleep(0.25)
    raise TimeoutError(f"timed out waiting for {url}: {last_error}")


def interactive_tutorials(
    *,
    notebooks: Sequence[Path],
    runner: Sequence[str],
    host: str,
    start_port: int,
    timeout_seconds: float,
) -> ValidationResult:
    env = os.environ.copy()
    failures: list[str] = []

    for index, notebook in enumerate(notebooks):
        if start_port <= 0:
            port = allocate_port(host)
        else:
            port = start_port + index
            if not port_is_available(host, port):
                raise RuntimeError(f"port is already in use: {host}:{port}")
        url = f"http://{host}:{port}"
        cmd = [
            *runner,
            "marimo",
            "edit",
            str(notebook),
            "--headless",
            "--no-token",
            "--host",
            host,
            "--port",
            str(port),
            "--timeout",
            "1",
        ]
        print(f"launching {notebook} at {url}", flush=True)
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            if proc.poll() is not None:
                failures.append(notebook.name)
                print_process_output(proc, notebook.name)
                continue
            wait_for_http(url, timeout_seconds)
            if proc.poll() is not None:
                failures.append(notebook.name)
                print_process_output(proc, notebook.name)
        except Exception as exc:
            failures.append(notebook.name)
            print(f"{notebook.name}: {exc}", file=sys.stderr)
        finally:
            terminate_process_group(proc)
            if notebook.name in failures:
                print_process_output(proc, notebook.name)

    return ValidationResult(returncode=1 if failures else 0, failures=failures)


def print_process_output(proc: subprocess.Popen[str], notebook_name: str) -> None:
    if proc.stdout is None:
        return
    try:
        output, _ = proc.communicate(timeout=2)
    except (subprocess.TimeoutExpired, ValueError):
        return
    if output:
        print(f"{notebook_name} process output:\n{output[-4000:]}", file=sys.stderr)


def terminate_process_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            return
        proc.wait(timeout=10)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("export", "interactive", "all"),
        default="all",
        help="Validation mode to run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "build" / "native",
        help="Directory for exported HTML files.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--start-port", type=int, default=0)
    parser.add_argument("--export-timeout", type=int, default=600)
    parser.add_argument("--interactive-timeout", type=float, default=30.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    runner = default_runner()
    notebooks = iter_tutorial_notebooks()
    failures: list[str] = []

    if args.mode in {"export", "all"}:
        result = export_tutorials(
            notebooks=notebooks,
            output_dir=args.output_dir,
            runner=runner,
            timeout_seconds=args.export_timeout,
        )
        failures.extend(f"export:{name}" for name in result.failures)

    if args.mode in {"interactive", "all"}:
        result = interactive_tutorials(
            notebooks=notebooks,
            runner=runner,
            host=args.host,
            start_port=args.start_port,
            timeout_seconds=args.interactive_timeout,
        )
        failures.extend(f"interactive:{name}" for name in result.failures)

    if failures:
        print("tutorial validation failed:", ", ".join(failures), file=sys.stderr)
        return 1
    print("tutorial validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
