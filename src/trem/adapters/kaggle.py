"""Kaggle adapter: kernel bundles pushed via the official CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from trem.adapters.base import AdapterError, extra_args, find_binary

MAIN_FILE = "trem_main.py"
METADATA_FILE = "kernel-metadata.json"


def _base() -> list[str]:
    binary = os.environ.get("TREM_KAGGLE_BIN", "kaggle")
    return [binary] + extra_args("TREM_KAGGLE_ARGS")


def config_path() -> Path:
    override = os.environ.get("KAGGLE_CONFIG_DIR")
    base = Path(override).expanduser() if override else Path.home() / ".kaggle"
    return base / "kaggle.json"


def probe() -> dict:
    """Check the kaggle CLI and credentials. Never raises, never logs secrets."""
    binary = os.environ.get("TREM_KAGGLE_BIN", "kaggle")
    if find_binary(binary) is None:
        return {"available": False, "reason": f"binary not found: {binary}"}
    path = config_path()
    try:
        credentials = json.loads(path.read_text())
    except OSError:
        return {"available": False, "reason": f"credentials not found: {path}"}
    except json.JSONDecodeError as exc:
        return {"available": False, "reason": f"credentials unreadable: {path} ({exc})"}
    username = credentials.get("username")
    if not username or not credentials.get("key"):
        return {"available": False, "reason": f"credentials incomplete: {path}"}
    return {"available": True, "username": username}


def slug_for(session: str) -> str:
    return f"trem-{session}".lower()


def main_for(script_name: str, argv: list[str], deps: bool) -> str:
    lines = ["import runpy", "import subprocess", "import sys"]
    if deps:
        lines.append(
            'subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])'
        )
    rendered = ", ".join([repr(script_name), *(repr(a) for a in argv)])
    lines.append(f"sys.argv = [{rendered}]")
    lines.append(f'runpy.run_path("{script_name}", run_name="__main__")')
    return "\n".join(lines) + "\n"


def build_kernel_dir(
    spec,
    machine: str,
    *,
    script: str | Path,
    seed: int,
    session: str,
    kernel_dir: str | Path,
    username: str | None,
) -> dict:
    """Assemble a pushable kernel directory. Pure apart from file writes."""
    script = Path(script)
    if not script.is_file():
        raise AdapterError(f"script not found: {script}")
    try:
        rendered = spec.run_cmd.format(seed=seed, out="/kaggle/working")
    except KeyError as exc:
        raise AdapterError(f"run_cmd has unknown placeholder {exc}; use {{seed}} and {{out}}")
    import shlex

    tokens = shlex.split(rendered)
    if tokens and "python" in Path(tokens[0]).name:
        tokens = tokens[1:]

    slug = slug_for(session)
    target = Path(kernel_dir)
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(script, target / script.name)
    if spec.deps:
        deps = Path(spec.deps)
        if not deps.is_file():
            raise AdapterError(f"deps not found: {deps}")
        shutil.copy2(deps, target / "requirements.txt")
    (target / MAIN_FILE).write_text(main_for(script.name, tokens, bool(spec.deps)))
    metadata = {
        "id": f"{username}/{slug}" if username else slug,
        "title": slug,
        "code_file": MAIN_FILE,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": machine != "cpu",
        "enable_internet": bool(spec.deps),
        "dataset_sources": [],
        "kernel_sources": [],
        "competition_sources": [],
    }
    (target / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n")
    return {"slug": slug, "dir": str(target), "ref": str(metadata["id"])}


def push(kernel_dir: str | Path, runner=None) -> None:
    from trem.adapters import base as base_mod

    run = runner or base_mod.run_step
    try:
        run(_base() + ["kernels", "push", "-p", str(kernel_dir)])
    except AdapterError as exc:
        raise AdapterError(f"{exc} (check the kernel id is yours)") from exc


def live_status(ref: str) -> str:
    try:
        result = subprocess.run(
            _base() + ["kernels", "status", ref],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AdapterError(f"kernels status failed: {exc}")
    if result.returncode != 0:
        raise AdapterError(result.stderr.strip()[-500:] or "kernels status failed")
    return result.stdout


def fetch(ref: str, out_dir: str | Path, runner=None) -> None:
    from trem.adapters import base as base_mod

    run = runner or base_mod.run_step
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run(_base() + ["kernels", "output", ref, "-p", str(out)])


def finished(stdout: str) -> bool:
    lowered = stdout.lower()
    return any(word in lowered for word in ("complete", "error", "failed", "cancelled"))


def wait(ref: str, *, interval: int = 60, _poll=None, _sleep=None) -> str:
    """Poll until the kernel reaches a terminal state. Returns final output."""
    import time

    poll = _poll or live_status
    sleep = _sleep or time.sleep
    while True:
        out = poll(ref)
        if finished(out):
            return out
        sleep(interval)
