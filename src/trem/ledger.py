"""Local run ledger: runs/<id>/run.json persists across invocations."""

from __future__ import annotations

import json
import os
import secrets
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

STATUSES = ("queued", "running", "done", "failed")


class CorruptRun(ValueError):
    """run.json exists but cannot be decoded into a Run."""


class InvalidRunId(ValueError):
    """run id is not a single safe path component."""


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
    base = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-")
    for attempt in range(10):
        run_id = base + secrets.token_hex(4)
        if attempt:
            run_id += f"-{attempt}"
        # mkdir(exist_ok=False) is the atomic allocation; exists()-then-mkdir races.
        try:
            _dir(runs_dir, run_id).mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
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
    raise RuntimeError(f"could not allocate a unique run id after 10 attempts under {runs_dir}")


def load(runs_dir: str | Path, run_id: str) -> Run:
    try:
        text = (_dir(runs_dir, run_id) / "run.json").read_text()
    except UnicodeDecodeError as exc:
        raise CorruptRun(f"corrupt run {run_id}: {exc}") from exc
    try:
        raw = json.loads(text)
        run = Run(**raw)
    except (json.JSONDecodeError, TypeError, KeyError) as exc:
        raise CorruptRun(f"corrupt run {run_id}: {exc}") from exc
    if run.id != run_id:
        raise CorruptRun(f"corrupt run {run_id}: id mismatch")
    return run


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
    if (
        not isinstance(run_id, str)
        or run_id in ("", ".", "..")
        or any(char in run_id for char in ("/", "\\", "\x00"))
    ):
        raise InvalidRunId(f"invalid run id: {run_id!r}")
    return Path(runs_dir) / run_id


def _write(runs_dir: str | Path, run: Run) -> None:
    path = _dir(runs_dir, run.id)
    path.mkdir(parents=True, exist_ok=True)
    target = path / "run.json"
    data = json.dumps(asdict(run), indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path, prefix="run.json.tmp.")
    try:
        with os.fdopen(fd, "w") as tmp:
            tmp.write(data)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
