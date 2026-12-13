"""Reproduction manifest written next to fetched artifacts."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def write(run_dir: str | Path, *, run, artifacts: list[str]) -> Path:
    manifest = {
        "run": run.id,
        "spec_hash": run.spec_hash,
        "seed": run.seed,
        "provider": run.provider,
        "machine": run.machine,
        "session": run.remote_ref,
        "artifacts": list(artifacts),
        "git": _git_sha(),
    }
    out = Path(run_dir) / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    return result.stdout.strip()
