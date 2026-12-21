"""Colab adapter: orchestrate google-colab-cli via subprocess."""

from __future__ import annotations

import os
import posixpath
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from trem.adapters.base import AdapterError, extra_args, find_binary

REMOTE_BASE = "/content/trem_runs"
GPU_FLAG = {"t4": "T4", "l4": "L4", "g4": "G4", "a100": "A100", "h100": "H100"}
TPU_VERSION = "v6e1"


@dataclass(frozen=True)
class Step:
    argv: list[str]
    stdin: str | None = None
    desc: str = ""
    idempotent: bool = False
    artifact: str | None = None


@dataclass(frozen=True)
class RunSequence:
    session: str
    remote_dir: str
    steps: list[Step] = field(default_factory=list)
    launcher: str = ""


def _base() -> list[str]:
    binary = os.environ.get("TREM_COLAB_BIN", "colab")
    return [binary] + extra_args("TREM_COLAB_ARGS")


def launcher_for(remote_script: str, argv: list[str], *, enter_dir: str | None = None) -> str:
    rendered = ", ".join(repr(a) for a in argv)
    if enter_dir is None:
        return (
            "import runpy\n"
            "import sys\n"
            f"sys.argv = [{rendered}]\n"
            # Assign: a bare runpy call would make IPython echo the whole namespace.
            f'_trem_ns = runpy.run_path({remote_script!r}, run_name="__main__")\n'
        )
    return (
        "import os\n"
        "import runpy\n"
        "import sys\n"
        f"sys.path.insert(0, {enter_dir!r})\n"
        f"os.chdir({enter_dir!r})\n"
        f"sys.argv = [{rendered}]\n"
        # Assign: a bare runpy call would make IPython echo the whole namespace.
        f'_trem_ns = runpy.run_path({remote_script!r}, run_name="__main__")\n'
    )


def _mkdir_stdin(remote_dir: str, inputs) -> str:
    if not inputs:
        return f"import os\nos.makedirs({remote_dir!r}, exist_ok=True)\n"
    dirs = [remote_dir]
    for inp in inputs:
        parent = posixpath.dirname(inp.remote)
        if parent:
            path = f"{remote_dir}/{parent}"
            if path not in dirs:
                dirs.append(path)
    return f"import os\nfor path in {dirs!r}:\n    os.makedirs(path, exist_ok=True)\n"


def build_run_steps(
    spec, machine: str, *, script: str | Path, seed: int, session: str
) -> RunSequence:
    """Provision, install, upload and execute. Pure: no subprocess here."""
    # Pre-flight before any billable step: the deps file must exist locally.
    if spec.deps and not Path(spec.deps).is_file():
        raise AdapterError(f"deps not found: {spec.deps}")
    remote_dir = f"{REMOTE_BASE}/{session}"
    script_name = Path(script).name
    for inp in spec.inputs:
        if inp.remote == script_name:
            raise AdapterError(f"input conflicts with the script name: {inp.remote}")
        if not Path(inp.local).is_file():
            raise AdapterError(f"input not found: {inp.remote}")
    remote_script = f"{remote_dir}/{script_name}"
    remote_out = f"{remote_dir}/out"
    try:
        rendered = spec.run_cmd.format(seed=seed, out=remote_out)
    except (KeyError, IndexError, ValueError, AttributeError, TypeError) as exc:
        raise AdapterError(f"run_cmd has unknown placeholder {exc!r}; use {{seed}} and {{out}}")
    tokens = shlex.split(rendered)
    if tokens and "python" in Path(tokens[0]).name:
        tokens = tokens[1:]
    if tokens and Path(tokens[0]).name == script_name:
        tokens = tokens[1:]
    launcher = launcher_for(
        remote_script,
        [script_name, *tokens],
        enter_dir=remote_dir if spec.inputs else None,
    )

    steps = [
        Step(
            _base() + ["new", "-s", session, *device_flags(machine)],
            desc="provision session",
        )
    ]
    # The contents API does not create intermediate directories, so make
    # the run directory first over stdin execution.
    steps.append(
        Step(
            _base() + ["exec", "-s", session],
            stdin=_mkdir_stdin(remote_dir, spec.inputs),
            desc="make remote dir",
            idempotent=True,
        )
    )
    if spec.deps:
        steps.append(
            Step(
                _base() + ["install", "-s", session, "-r", spec.deps],
                desc="install deps",
                idempotent=True,
            )
        )
    steps.append(
        Step(
            _base() + ["upload", "-s", session, str(script), remote_script],
            desc="upload script",
            idempotent=True,
        )
    )
    for inp in spec.inputs:
        steps.append(
            Step(
                _base() + ["upload", "-s", session, str(inp.local), f"{remote_dir}/{inp.remote}"],
                desc=f"upload input {inp.remote}",
                idempotent=True,
            )
        )
    steps.append(Step(_base() + ["exec", "-s", session], stdin=launcher, desc="execute script"))
    return RunSequence(session=session, remote_dir=remote_dir, steps=steps, launcher=launcher)


def build_collect_steps(
    session: str, remote_dir: str, artifacts: list[str], local_dir: str | Path
) -> list[Step]:
    """Download artifacts and export the session log. Pure."""
    local = Path(local_dir)
    # Download steps are not idempotent: one attempt each, recovery is
    # `trem fetch`. The log export stays retryable.
    steps = [
        Step(
            _base() + ["download", "-s", session, f"{remote_dir}/{name}", str(local / name)],
            desc=f"download {name}",
            artifact=name,
        )
        for name in artifacts
    ]
    steps.append(
        Step(
            _base() + ["log", "-s", session, "-o", str(local / "session_log.md")],
            desc="export log",
            idempotent=True,
        )
    )
    return steps


def build_stop_step(session: str) -> Step:
    return Step(_base() + ["stop", "-s", session], desc="stop session")


def device_flags(machine: str) -> list[str]:
    if machine == "cpu":
        return []
    if machine == "tpu":
        return ["--tpu", TPU_VERSION]
    try:
        return ["--gpu", GPU_FLAG[machine]]
    except KeyError:
        raise AdapterError(f"unknown machine for colab: {machine}")


def probe() -> dict:
    """Check the colab CLI without side effects. Never raises."""
    binary = os.environ.get("TREM_COLAB_BIN", "colab")
    if find_binary(binary) is None:
        return {"available": False, "reason": f"binary not found: {binary}", "missing_binary": True}
    try:
        version = subprocess.run(
            [binary, "version"], check=False, capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": f"colab version failed: {exc}"}
    if version.returncode != 0:
        return {"available": False, "reason": version.stderr.strip()[-500:]}
    try:
        sessions = subprocess.run(
            [binary, "sessions"], check=False, capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": f"colab sessions failed: {exc}"}
    if sessions.returncode != 0:
        return {"available": False, "reason": sessions.stderr.strip()[-500:]}
    return {"available": True, "version": version.stdout.strip()[-100:]}


def quota(_run=None) -> dict:
    """Compute-unit balance and usage rate. Never raises."""
    import re

    binary = os.environ.get("TREM_COLAB_BIN", "colab")
    if find_binary(binary) is None:
        return {"available": False, "reason": f"binary not found: {binary}"}
    run = _run or _usage
    try:
        out = run()
    except OSError as exc:
        return {"available": False, "reason": str(exc)}
    if out is None:
        return {"available": False, "reason": "quota check failed"}
    balance = re.search(r"Current balance:\s*([0-9.]+)", out)
    rate = re.search(r"Usage rate:\s*([0-9.]+)", out)
    if not balance:
        return {"available": False, "reason": "unrecognized usage output"}
    try:
        balance_cu = float(balance.group(1))
        rate_cu = float(rate.group(1)) if rate else 0.0
    except ValueError:
        return {"available": False, "reason": "unrecognized usage output"}
    return {"available": True, "balance_cu": balance_cu, "rate_cu_per_h": rate_cu}


def _usage() -> str | None:
    try:
        result = subprocess.run(
            _base() + ["usage"], check=False, capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout
