from pathlib import Path

import pytest

from trem import skill

REPO_ROOT = Path(__file__).resolve().parents[1]


def vendored_path() -> Path:
    return Path(skill.__file__).resolve().parent / "skill_data" / "SKILL.md"


def test_install_default_is_vendored_and_offline(tmp_path):
    def boom(_url):
        raise AssertionError("default install must not fetch from the network")

    out = skill.install(None, tmp_path / "trem", _fetch=boom)
    assert out.read_bytes() == vendored_path().read_bytes()
    assert out.parent.name == "trem"


def test_vendored_copy_matches_repo_skill():
    assert vendored_path().read_bytes() == (REPO_ROOT / "skills" / "trem" / "SKILL.md").read_bytes()


def test_install_copies_skill(tmp_path, monkeypatch):
    monkeypatch.setenv("TREM_SKILLS_DIR", str(tmp_path))

    out = skill.install("https://example.invalid/SKILL.md", _fetch=lambda url: "# trem\n")
    assert out.read_text() == "# trem\n"
    assert out.parent.name == "trem"


def test_install_rejects_bad_source(tmp_path):
    with pytest.raises(skill.SkillError, match="cannot fetch"):
        skill.install("file:///nonexistent-dir-xyz/SKILL.md", dest=tmp_path / "s")


def test_install_reads_file_url(tmp_path):
    src = tmp_path / "SKILL.md"
    src.write_text("# local\n")
    out = skill.install(src.as_uri(), dest=tmp_path / "skills")
    assert out.read_text() == "# local\n"


def test_install_missing_vendored_file_raises(tmp_path, monkeypatch):
    class _Missing:
        def joinpath(self, *parts):
            return self

        def read_text(self, encoding=None):
            raise FileNotFoundError("gone")

    monkeypatch.setattr(skill, "files", lambda package: _Missing())
    with pytest.raises(skill.SkillError, match="vendored skill missing"):
        skill.install(None, tmp_path / "skills")


def test_default_dest_honors_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TREM_SKILLS_DIR", str(tmp_path / "skills"))
    assert skill.default_dest() == tmp_path / "skills" / "trem"
