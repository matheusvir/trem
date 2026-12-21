"""Kaggle adapter: kernel bundles pushed via the official CLI."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
from pathlib import Path

from trem.adapters.base import AdapterError, extra_args, find_binary

MAIN_FILE = "trem_main.py"
METADATA_FILE = "kernel-metadata.json"


def _base() -> list[str]:
    binary = os.environ.get("TREM_KAGGLE_BIN", "kaggle")
    return [binary] + extra_args("TREM_KAGGLE_ARGS")


def _config_dir() -> Path:
    override = os.environ.get("KAGGLE_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".kaggle"


def oauth_username() -> str | None:
    """Owner for kernel ids, from the CLI's own OAuth cache. Never logs secrets."""
    if override := os.environ.get("TREM_KAGGLE_USER"):
        return override
    try:
        cached = json.loads((_config_dir() / "credentials.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    username = cached.get("username")
    return username or None


def _has_local_creds() -> bool:
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    base = _config_dir()
    return any(
        (base / name).exists() for name in ("access_token", "credentials.json", "kaggle.json")
    )


def probe(_local=None, _live=None) -> dict:
    """Check kaggle auth end to end. Never raises, never logs secrets."""
    binary = os.environ.get("TREM_KAGGLE_BIN", "kaggle")
    if find_binary(binary) is None:
        return {"available": False, "reason": f"binary not found: {binary}", "missing_binary": True}
    has_creds = (_local or _has_local_creds)()
    if not has_creds:
        return {"available": False, "reason": "not logged in (run `kaggle auth login`)"}
    live = _live or _live_quota
    try:
        ok = live()
    except OSError as exc:
        return {"available": False, "reason": f"quota check failed: {exc}"}
    if not ok:
        return {
            "available": False,
            "reason": "kaggle API rejected credentials (run `kaggle auth login`; "
            "a stale kaggle.json shadows the login, move it aside)",
        }
    return {"available": True}


def _live_quota() -> bool:
    try:
        result = subprocess.run(
            _base() + ["quota"],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def quota(_run=None) -> dict:
    """GPU/TPU hours per resource. Never raises."""
    binary = os.environ.get("TREM_KAGGLE_BIN", "kaggle")
    if find_binary(binary) is None:
        return {"available": False, "reason": f"binary not found: {binary}", "missing_binary": True}
    run = _run or _quota_table
    try:
        out = run()
    except OSError as exc:
        return {"available": False, "reason": str(exc)}
    if out is None:
        return {"available": False, "reason": "quota check failed"}
    resources: dict[str, dict[str, str]] = {}
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4 or parts[0] == "resource" or set(parts[0]) == {"-"}:
            continue
        resources[parts[0]] = {"used": parts[1], "remaining": parts[2], "total": parts[3]}
    if not resources:
        return {"available": False, "reason": "unrecognized quota output"}
    return {"available": True, "resources": resources}


def _quota_table() -> str | None:
    try:
        result = subprocess.run(
            _base() + ["quota"],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def slug_for(session: str) -> str:
    return f"trem-{session}".lower()


def _pip_specs(deps: str | Path) -> list[str]:
    """Requirement strings, without relying on any remote file layout."""
    specs = []
    for line in Path(deps).read_text().splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith(("#", "-")):
            continue
        specs.append(line)
    return specs


def main_for(
    script_name: str,
    script_text: str,
    argv: list[str],
    reqs: list[str],
    inputs: dict[str, str] | None = None,
) -> str:
    """Self-contained launcher: the script travels inside, exec'd as __main__."""
    lines = ["import subprocess", "import sys"]
    if inputs:
        lines.insert(0, "import os")
        lines.insert(0, "import base64")
    if reqs:
        rendered_reqs = ", ".join([repr(r) for r in reqs])
        lines.append(
            'subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", '
            f"{rendered_reqs}])"
        )
    if inputs:
        lines.append(f"_trem_inputs = {inputs!r}")
        lines.append("for _trem_name, _trem_data in _trem_inputs.items():")
        lines.append("    _trem_path = os.path.join(os.getcwd(), _trem_name)")
        lines.append("    os.makedirs(os.path.dirname(_trem_path), exist_ok=True)")
        lines.append("    with open(_trem_path, 'wb') as _trem_file:")
        lines.append("        _trem_file.write(base64.b64decode(_trem_data))")
        lines.append("sys.path.insert(0, os.getcwd())")
    rendered = ", ".join([repr(script_name), *(repr(a) for a in argv)])
    lines.append(f"sys.argv = [{rendered}]")
    lines.append(f"_trem_source = {script_text!r}")
    # Assign: a bare exec would make IPython echo the whole namespace.
    lines.append('_trem_ns = exec(compile(_trem_source, "train.py", "exec"))')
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
    if machine == "tpu":
        raise AdapterError("tpu is only available on colab")
    try:
        rendered = spec.run_cmd.format(seed=seed, out="/kaggle/working")
    except (KeyError, IndexError, ValueError, AttributeError, TypeError) as exc:
        raise AdapterError(f"run_cmd has unknown placeholder {exc!r}; use {{seed}} and {{out}}")
    import shlex

    tokens = shlex.split(rendered)
    if tokens and "python" in Path(tokens[0]).name:
        tokens = tokens[1:]
    if tokens and Path(tokens[0]).name == script.name:
        tokens = tokens[1:]

    slug = slug_for(session)
    owner = username if username is not None else oauth_username()
    ref = f"{owner}/{slug}" if owner else slug
    target = Path(kernel_dir)
    target.mkdir(parents=True, exist_ok=True)
    reqs: list[str] = []
    if spec.deps:
        deps = Path(spec.deps)
        if not deps.is_file():
            raise AdapterError(f"deps not found: {deps}")
        reqs = _pip_specs(deps)
    files: dict[str, str] = {}
    for inp in spec.inputs:
        if inp.remote == script.name:
            raise AdapterError(f"input conflicts with the script name: {inp.remote}")
        if not Path(inp.local).is_file():
            raise AdapterError(f"input not found: {inp.remote}")
        files[inp.remote] = base64.b64encode(Path(inp.local).read_bytes()).decode("ascii")
    (target / MAIN_FILE).write_text(main_for(script.name, script.read_text(), tokens, reqs, files))
    metadata = {
        "id": ref,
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
    return {"slug": slug, "dir": str(target), "ref": ref}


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
            check=False,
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


TERMINAL_TOKENS = {"COMPLETE", "ERROR", "CANCELLED"}
_STATUS_RE = re.compile(r"KernelWorkerStatus[.:]\s*(\w+)")


def _status_token(stdout: str) -> str | None:
    matches = _STATUS_RE.findall(stdout)
    return matches[-1].upper() if matches else None


def finished(stdout: str) -> bool:
    """True only when the parsed status token is terminal."""
    return _status_token(stdout) in TERMINAL_TOKENS


def succeeded(stdout: str) -> bool:
    """Terminal output counts as success only when the token is COMPLETE."""
    return _status_token(stdout) == "COMPLETE"


class WaitTimeout(TimeoutError):
    """The kernel stayed non-terminal for the whole wait budget."""

    def __init__(self, last_output: str):
        super().__init__(last_output)
        self.last_output = last_output


def wait(
    ref: str,
    *,
    interval: int = 60,
    timeout_s: int = 43200,
    _poll=None,
    _sleep=None,
) -> str:
    """Poll until terminal; elapsed is accumulated sleeps, not wall clock."""
    import time

    poll = _poll or live_status
    sleep = _sleep or time.sleep
    # A non-positive interval would never advance elapsed; keep the ceiling reachable.
    interval = max(1, interval)
    elapsed = 0
    while True:
        out = poll(ref)
        if finished(out):
            return out
        if elapsed >= timeout_s:
            raise WaitTimeout(out)
        sleep(interval)
        elapsed += interval
