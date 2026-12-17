"""Reproduction manifest written next to fetched artifacts."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import trem


def capture_env(script_dir: str | Path, colab_version: str | None = None) -> dict:
    """Snapshot git and tool versions at dispatch time. Never raises.

    Git is inspected in `script_dir` (the project being run). git_dirty is
    tri-state: True/False when verified, None when git could not be consulted
    (not a repo, failure, timeout). Dirty means the whole repo has porcelain
    changes, untracked files included. Version probes use only the binary
    (`TREM_*_BIN`); `TREM_*_ARGS` do not apply, so malformed extra args
    cannot raise here.
    """
    cwd = Path(script_dir)
    if colab_version is None:
        colab_version = _first_line([os.environ.get("TREM_COLAB_BIN", "colab"), "version"])
    return {
        "git_sha": _git_sha(cwd),
        "git_dirty": _git_dirty(cwd),
        "tool_versions": {
            "trem": getattr(trem, "__version__", "unknown"),
            "colab": colab_version,
            "kaggle": _first_line([os.environ.get("TREM_KAGGLE_BIN", "kaggle"), "--version"]),
        },
    }


def write(run_dir: str | Path, *, run, artifacts: list[str]) -> Path:
    manifest = {
        "run": run.id,
        "spec_hash": run.spec_hash,
        "seed": run.seed,
        "provider": run.provider,
        "machine": run.machine,
        "session": run.remote_ref,
        "artifacts": list(artifacts),
        # Legacy key kept so older external readers of manifest["git"] work.
        "git": run.git_sha,
        "git_sha": run.git_sha,
        "git_dirty": run.git_dirty,
        "tools": dict(run.tool_versions),
    }
    out = Path(run_dir) / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def _run(argv: list[str], cwd: str | Path | None) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            argv, cwd=cwd, check=False, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _git_sha(cwd: Path) -> str:
    result = _run(["git", "rev-parse", "HEAD"], cwd)
    if result is None or result.returncode != 0:
        return "unknown"
    return result.stdout.strip() or "unknown"


def _git_dirty(cwd: Path) -> bool | None:
    result = _run(["git", "status", "--porcelain"], cwd)
    if result is None or result.returncode != 0:
        return None
    return bool(result.stdout.strip())


def _first_line(argv: list[str]) -> str:
    result = _run(argv, None)
    if result is None or result.returncode != 0:
        return "unknown"
    lines = result.stdout.strip().splitlines()
    return lines[0].strip() if lines else "unknown"
