import pytest

from trem import skill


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


def test_default_dest_honors_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TREM_SKILLS_DIR", str(tmp_path / "skills"))
    assert skill.default_dest() == tmp_path / "skills" / "trem"
