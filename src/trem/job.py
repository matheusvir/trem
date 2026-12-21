"""Job spec: the per-project contract for a dispatchable training job."""

from __future__ import annotations

import math
import posixpath
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath

import yaml

ACCELERATORS = ("none", "gpu-t4", "gpu-l4", "gpu-g4", "gpu-a100", "gpu-h100", "gpu-any", "tpu")
SIZES = ("light", "medium", "long")
SIZE_HOURS = {"light": 2.0, "medium": 12.0, "long": None}
PROVIDERS = ("kaggle", "colab")
DEFAULT_PROVIDER_PREF = ["colab", "kaggle"]

KNOWN_KEYS = {
    "accelerator",
    "vram_gb",
    "size",
    "est_hours",
    "deps",
    "inputs",
    "artifacts",
    "provider_pref",
    "run_cmd",
}

SKELETON = """\
# trem job spec. analyze drafts it, a human confirms it.
accelerator: none  # none | gpu-t4 | gpu-l4 | gpu-g4 | gpu-a100 | gpu-h100 | gpu-any | tpu
vram_gb: 0
size: light  # light (2h default) | medium (est_hours < 12h) | long (needs chaining)
# est_hours: 6  # exact estimate; medium needs est_hours < 12 to fit
deps: requirements.txt  # or null
# inputs: [model.py, data/loader.py]  # extra project files uploaded with the script
artifacts:
  - metrics.json
provider_pref: [colab, kaggle]
run_cmd: "python train.py --seed {seed}"
"""


class JobError(ValueError):
    """Invalid job spec."""


@dataclass(frozen=True)
class Input:
    local: str  # absolute after job.load, like deps
    remote: str  # normalized relative posix path on the runner


@dataclass(frozen=True)
class JobSpec:
    accelerator: str = "none"
    vram_gb: float = 0
    size: str = "medium"
    est_hours: float | None = None
    deps: str | None = None
    inputs: list[Input] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    provider_pref: list[str] = field(default_factory=lambda: list(DEFAULT_PROVIDER_PREF))
    run_cmd: str = "python train.py --seed {seed}"

    def effective_hours(self) -> float | None:
        if self.est_hours is not None:
            return self.est_hours
        return SIZE_HOURS[self.size]

    def needs_chain(self) -> bool:
        hours = self.effective_hours()
        return hours is None or hours >= 12


def load(path: str | Path) -> JobSpec:
    try:
        text = Path(path).read_text()
    except (OSError, UnicodeDecodeError) as exc:
        detail = " ".join(str(exc).split())
        raise JobError(f"cannot read job file: {detail}") from exc
    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        detail = " ".join(str(exc).split())
        raise JobError(f"invalid YAML: {detail}") from exc
    if not isinstance(raw, dict):
        raise JobError("job file must contain a mapping")
    unknown = set(raw) - KNOWN_KEYS
    if unknown:
        raise JobError(f"unknown keys: {sorted(unknown)}")
    spec = validate(dict(raw))
    config_dir = Path(path).resolve().parent
    if isinstance(spec.deps, str) and spec.deps:
        deps = Path(spec.deps)
        if not deps.is_absolute():
            spec = replace(spec, deps=str(config_dir / deps))
    if spec.inputs:
        resolved = []
        for inp in spec.inputs:
            local = Path(inp.local)
            if not local.is_absolute():
                local = config_dir / local
            resolved.append(replace(inp, local=str(local)))
        spec = replace(spec, inputs=resolved)
    return spec


def _escapes_run_dir(name: str) -> bool:
    """True when an artifact path is absolute or normalizes outside its base."""
    if PurePosixPath(name).is_absolute():
        return True
    normalized = posixpath.normpath(name)
    return normalized == ".." or normalized.startswith("../")


def validate(raw: dict) -> JobSpec:
    accelerator = raw.get("accelerator", "none")
    if accelerator not in ACCELERATORS:
        raise JobError(f"accelerator must be one of {list(ACCELERATORS)}")

    try:
        vram_gb = float(raw.get("vram_gb", 0))
    except (TypeError, ValueError):
        raise JobError("vram_gb must be a number")
    if not math.isfinite(vram_gb):
        raise JobError("vram_gb must be a finite number")
    if vram_gb < 0:
        raise JobError("vram_gb must be >= 0")
    if accelerator == "none" and vram_gb != 0:
        raise JobError("vram_gb must be 0 when accelerator is none")

    size = raw.get("size", "medium")
    if size not in SIZES:
        raise JobError(f"size must be one of {list(SIZES)}")

    est_hours = raw.get("est_hours")
    if est_hours is not None:
        try:
            est_hours = float(est_hours)
        except (TypeError, ValueError):
            raise JobError("est_hours must be a number")
        if not math.isfinite(est_hours):
            raise JobError("est_hours must be a finite number")
        if est_hours <= 0:
            raise JobError("est_hours must be > 0")

    artifacts = raw.get("artifacts", [])
    if not isinstance(artifacts, list) or not all(isinstance(a, str) for a in artifacts):
        raise JobError("artifacts must be a list of strings")
    for name in artifacts:
        if _escapes_run_dir(name):
            raise JobError(f"artifact must be a relative path inside the run dir: {name!r}")

    raw_inputs = raw.get("inputs", [])
    if not isinstance(raw_inputs, list) or not all(isinstance(n, str) for n in raw_inputs):
        raise JobError("inputs must be a list of strings")
    inputs: list[Input] = []
    seen_remotes: set[str] = set()
    for name in raw_inputs:
        if (
            not name
            or PurePosixPath(name).is_absolute()
            or _escapes_run_dir(name)
            or name.endswith("/")
            or "\\" in name
            or posixpath.normpath(name) == "."
        ):
            raise JobError(f"input must be a relative file path: {name!r}")
        remote = posixpath.normpath(name)
        if remote in seen_remotes:
            raise JobError(f"duplicate input: {name!r}")
        seen_remotes.add(remote)
        inputs.append(Input(local=name, remote=remote))

    provider_pref = raw.get("provider_pref", list(DEFAULT_PROVIDER_PREF))
    if not isinstance(provider_pref, list) or not provider_pref:
        raise JobError("provider_pref must be a non-empty list")
    bad = [p for p in provider_pref if p not in PROVIDERS]
    if bad:
        raise JobError(f"unknown providers: {bad}")

    run_cmd = raw.get("run_cmd", "python train.py --seed {seed}")
    if not isinstance(run_cmd, str) or not run_cmd.strip():
        raise JobError("run_cmd must be a non-empty string")
    if "{seed}" not in run_cmd:
        raise JobError("run_cmd must contain a {seed} placeholder")
    try:
        run_cmd.format(seed=0, out="out")
    except (KeyError, IndexError, ValueError, AttributeError, TypeError) as exc:
        raise JobError(
            f"run_cmd has invalid placeholder ({exc}); allowed placeholders are "
            "{seed} and {out}, and literal braces need {{ }} doubling"
        ) from exc

    return JobSpec(
        accelerator=accelerator,
        vram_gb=vram_gb,
        size=size,
        est_hours=est_hours,
        deps=raw.get("deps"),
        inputs=inputs,
        artifacts=list(artifacts),
        provider_pref=list(provider_pref),
        run_cmd=run_cmd,
    )


def write_skeleton(path: str | Path) -> Path:
    out = Path(path)
    if out.exists():
        raise JobError(f"refusing to overwrite existing file: {out}")
    out.write_text(SKELETON)
    return out


def dump(path: str | Path, raw: dict) -> JobSpec:
    spec = validate(raw)
    out = Path(path)
    if out.exists():
        raise JobError(f"refusing to overwrite existing file: {out}")
    out.write_text(yaml.safe_dump(raw, sort_keys=False))
    return spec
