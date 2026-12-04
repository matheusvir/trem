"""Shared ground for provider adapters."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess


class AdapterError(Exception):
    """A provider step failed or cannot be built."""


def find_binary(name: str) -> str | None:
    return shutil.which(name)


def extra_args(env_var: str) -> list[str]:
    raw = os.environ.get(env_var, "")
    return shlex.split(raw) if raw.strip() else []


def run_step(argv: list[str], stdin_text: str | None = None) -> None:
    try:
        subprocess.run(argv, input=stdin_text, text=True, check=True)
    except FileNotFoundError:
        raise AdapterError(f"binary not found: {argv[0]}")
    except subprocess.CalledProcessError as exc:
        raise AdapterError(f"step failed (exit {exc.returncode}): {' '.join(argv)}")
