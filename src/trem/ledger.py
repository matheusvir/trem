"""Local run ledger: runs/<id>/run.json persists across invocations."""

from __future__ import annotations

import json
import secrets
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

STATUSES = ("queued", "running", "done", "failed")


@dataclass
class Run:
    id: str
    spec_hash: str
    seed: int
    provider: str
    machine: str
    remote_ref: str = ""
    remote_dir: str = ""
    status: str = "queued"
    submitted_at: str = ""
    finished_at: str = ""
    git_sha: str = "unknown"
    git_dirty: bool | None = None
    tool_versions: dict = field(default_factory=dict)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _now() -> str:
    return now()


def create(
    runs_dir: str | Path,
    *,
    spec_hash: str,
    seed: int,
    provider: str,
    machine: str,
    git_sha: str = "unknown",
    git_dirty: bool | None = None,
    tool_versions: dict | None = None,
) -> Run:
    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
    run = Run(
        id=run_id,
        spec_hash=spec_hash,
        seed=seed,
        provider=provider,
        machine=machine,
        submitted_at=_now(),
        git_sha=git_sha,
        git_dirty=git_dirty,
        tool_versions=dict(tool_versions or {}),
    )
    _write(runs_dir, run)
    return run


def load(runs_dir: str | Path, run_id: str) -> Run:
    raw = json.loads((_dir(runs_dir, run_id) / "run.json").read_text())
    return Run(**raw)


def update(runs_dir: str | Path, run_id: str, **fields) -> Run:
    run = load(runs_dir, run_id)
    for key, value in fields.items():
        if key not in Run.__dataclass_fields__ or key == "id":
            raise KeyError(f"unknown or immutable field: {key}")
        if key == "status" and value not in STATUSES:
            raise ValueError(f"status must be one of {list(STATUSES)}")
        object.__setattr__(run, key, value)
    _write(runs_dir, run)
    return run


def _dir(runs_dir: str | Path, run_id: str) -> Path:
    return Path(runs_dir) / run_id


def _write(runs_dir: str | Path, run: Run) -> None:
    path = _dir(runs_dir, run.id)
    path.mkdir(parents=True, exist_ok=True)
    (path / "run.json").write_text(json.dumps(asdict(run), indent=2) + "\n")
