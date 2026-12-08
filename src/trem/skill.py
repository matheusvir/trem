"""Install the agent skill into user scope."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

DEFAULT_SOURCE = "https://raw.githubusercontent.com/matheusvir/trem/main/skills/trem/SKILL.md"
SKILL_FILE = "SKILL.md"


class SkillError(Exception):
    """The skill cannot be installed."""


def default_dest() -> Path:
    root = os.environ.get("TREM_SKILLS_DIR", Path.home() / ".config" / "opencode" / "skills")
    return Path(root) / "trem"


def install(source: str = DEFAULT_SOURCE, dest: str | Path | None = None, *, _fetch=None) -> Path:
    text = (_fetch or _download)(source)
    target = Path(dest) if dest else default_dest()
    target.mkdir(parents=True, exist_ok=True)
    out = target / SKILL_FILE
    out.write_text(text)
    return out


def _download(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read().decode("utf-8")
    except (OSError, ValueError) as exc:
        raise SkillError(f"cannot fetch skill from {url}: {exc}")
