"""Local run ledger: runs/<id>/run.json persists across invocations."""

from __future__ import annotations

import json
import secrets
from dataclasses import asdict, dataclass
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
        )
        _write(runs_dir, run)
        return run
    raise RuntimeError(f"could not allocate a unique run id after 10 attempts under {runs_dir}")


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
