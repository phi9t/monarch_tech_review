"""Tests for production tutorial validation helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from monarch_utils import tutorials
from scripts import validate_tutorials


def test_tutorial_manifest_matches_notebooks_directory(notebooks_dir: Path) -> None:
    expected = sorted(
        path.name for path in notebooks_dir.glob("*.py") if path.name != "train.py"
    )
    assert [path.name for path in tutorials.iter_tutorial_notebooks()] == expected


def test_export_tutorials_returns_failure_when_any_export_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[str]] = []

    def fake_run(
        cmd: list[str],
        env: dict[str, str],
        capture_output: bool,
        text: bool,
        timeout: int,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        notebook = Path(cmd[cmd.index("html") + 1]).name
        return subprocess.CompletedProcess(
            cmd,
            1 if notebook == "02_interactive_devx.py" else 0,
            stdout=f"stdout {notebook}",
            stderr=f"stderr {notebook}",
        )

    monkeypatch.setattr(validate_tutorials.subprocess, "run", fake_run)

    result = validate_tutorials.export_tutorials(
        notebooks=[
            Path("notebooks/01_history_and_vision.py"),
            Path("notebooks/02_interactive_devx.py"),
        ],
        output_dir=tmp_path,
        runner=["uv", "run"],
        timeout_seconds=30,
    )

    assert result.returncode == 1
    assert result.failures == ["02_interactive_devx.py"]
    assert len(calls) == 2


def test_interactive_tutorials_launches_each_notebook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launched: list[list[str]] = []
    polled: list[str] = []

    class FakeProcess:
        def __init__(self, cmd: list[str]) -> None:
            self.cmd = cmd

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            return None

        def wait(self, timeout: int) -> int:
            return 0

        def kill(self) -> None:
            return None

    def fake_popen(
        cmd: list[str],
        env: dict[str, str],
        stdout: int,
        stderr: int,
        text: bool,
        start_new_session: bool,
    ) -> FakeProcess:
        launched.append(cmd)
        return FakeProcess(cmd)

    def fake_wait_for_http(url: str, timeout_seconds: float) -> None:
        polled.append(url)

    monkeypatch.setattr(validate_tutorials.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(validate_tutorials, "wait_for_http", fake_wait_for_http)
    monkeypatch.setattr(
        validate_tutorials, "terminate_process_group", lambda proc: None
    )

    result = validate_tutorials.interactive_tutorials(
        notebooks=[
            Path("notebooks/01_history_and_vision.py"),
            Path("notebooks/02_interactive_devx.py"),
        ],
        runner=["uv", "run"],
        host="127.0.0.1",
        start_port=29000,
        timeout_seconds=5.0,
    )

    assert result.returncode == 0
    assert len(launched) == 2
    assert launched[0][2:5] == ["marimo", "edit", "notebooks/01_history_and_vision.py"]
    assert "--headless" in launched[0]
    assert "--no-token" in launched[0]
    assert polled == ["http://127.0.0.1:29000", "http://127.0.0.1:29001"]


def test_default_runner_uses_uv_when_active_env_lacks_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIRTUAL_ENV", "/tmp/project/.venv")
    monkeypatch.setattr(validate_tutorials, "module_available", lambda name: False)
    monkeypatch.setattr(validate_tutorials, "uv_command", lambda: "/bin/uv")

    assert validate_tutorials.default_runner() == [
        "env",
        "-u",
        "VIRTUAL_ENV",
        "/bin/uv",
        "run",
    ]


def test_interactive_tutorials_rejects_busy_requested_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        validate_tutorials, "port_is_available", lambda host, port: False
    )

    with pytest.raises(RuntimeError, match="port is already in use"):
        validate_tutorials.interactive_tutorials(
            notebooks=[Path("notebooks/01_history_and_vision.py")],
            runner=["uv", "run"],
            host="127.0.0.1",
            start_port=29000,
            timeout_seconds=5.0,
        )


def test_interactive_tutorials_starts_process_group_and_cleans_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    popen_kwargs: dict[str, object] = {}
    terminated: list[int] = []

    class FakeProcess:
        pid = 12345

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            raise AssertionError("cleanup must target the process group")

        def wait(self, timeout: int) -> int:
            return 0

    def fake_popen(*args, **kwargs) -> FakeProcess:
        popen_kwargs.update(kwargs)
        return FakeProcess()

    monkeypatch.setattr(validate_tutorials, "allocate_port", lambda host: 29000)
    monkeypatch.setattr(validate_tutorials.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(validate_tutorials, "wait_for_http", lambda url, timeout: None)
    monkeypatch.setattr(
        validate_tutorials.os, "killpg", lambda pgid, signal: terminated.append(pgid)
    )
    monkeypatch.setattr(validate_tutorials.os, "getpgid", lambda pid: pid + 1)

    result = validate_tutorials.interactive_tutorials(
        notebooks=[Path("notebooks/01_history_and_vision.py")],
        runner=["uv", "run"],
        host="127.0.0.1",
        start_port=0,
        timeout_seconds=5.0,
    )

    assert result.returncode == 0
    assert popen_kwargs["start_new_session"] is True
    assert terminated == [12346]


def test_export_tutorials_reports_timeouts_as_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=30, output="partial")

    monkeypatch.setattr(validate_tutorials.subprocess, "run", fake_run)

    result = validate_tutorials.export_tutorials(
        notebooks=[Path("notebooks/01_history_and_vision.py")],
        output_dir=tmp_path,
        runner=["uv", "run"],
        timeout_seconds=30,
    )

    assert result.returncode == 1
    assert result.failures == ["01_history_and_vision.py"]
