"""Shared ground for provider adapters."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time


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


def run_with_retry(
    argv: list[str],
    stdin_text: str | None = None,
    *,
    attempts: int = 4,
    backoff_s: int = 15,
    _sleep=None,
) -> None:
    """Retry an idempotent step. Never use this for the main execution."""
    sleep = _sleep or time.sleep
    for attempt in range(1, attempts + 1):
        try:
            run_step(argv, stdin_text)
            return
        except AdapterError:
            if attempt == attempts:
                raise
            sleep(backoff_s)
    raise AssertionError("unreachable")
