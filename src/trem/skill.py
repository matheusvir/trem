"""Install the agent skill into user scope."""

from __future__ import annotations

import os
import urllib.request
from importlib.resources import files
from pathlib import Path

SKILL_FILE = "SKILL.md"
VENDORED_PACKAGE = "trem"
VENDORED_DIR = "skill_data"


class SkillError(Exception):
    """The skill cannot be installed."""


def default_dest() -> Path:
    root = os.environ.get("TREM_SKILLS_DIR", Path.home() / ".config" / "opencode" / "skills")
    return Path(root) / "trem"


def install(source: str | None = None, dest: str | Path | None = None, *, _fetch=None) -> Path:
    if source is None:
        text = _vendored_text()
    else:
        text = (_fetch or _download)(source)
    target = Path(dest) if dest else default_dest()
    target.mkdir(parents=True, exist_ok=True)
    out = target / SKILL_FILE
    out.write_text(text, encoding="utf-8")
    return out


def _vendored_text() -> str:
    """Read the skill shipped inside the package. No network, ever."""
    resource = files(VENDORED_PACKAGE).joinpath(VENDORED_DIR, SKILL_FILE)
    try:
        return resource.read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError) as exc:
        raise SkillError(f"vendored skill missing: {exc}")


def _download(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read().decode("utf-8")
    except (OSError, ValueError) as exc:
        raise SkillError(f"cannot fetch skill from {url}: {exc}")
