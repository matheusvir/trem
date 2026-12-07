"""Install the agent skill from the skill repo into user scope."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

DEFAULT_SOURCE = "https://github.com/matheusvir/trem-skills"
SKILL_PATH = Path("trem") / "SKILL.md"


class SkillError(Exception):
    """The skill cannot be installed."""


def default_dest() -> Path:
    root = os.environ.get("TREM_SKILLS_DIR", Path.home() / ".config" / "opencode" / "skills")
    return Path(root) / "trem"


def install(source: str = DEFAULT_SOURCE, dest: str | Path | None = None, *, _clone=None) -> Path:
    target = Path(dest) if dest else default_dest()
    clone = _clone or _git_clone
    with tempfile.TemporaryDirectory(prefix="trem-skill-") as tmp:
        clone(source, tmp)
        src = Path(tmp) / SKILL_PATH
        if not src.is_file():
            raise SkillError(f"skill not found in {source}")
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target / "SKILL.md")
    return target / "SKILL.md"


def _git_clone(source: str, tmp: str) -> None:
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", source, tmp],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SkillError(f"cannot fetch skills from {source}: {exc}")
