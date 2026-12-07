import pytest

from trem import skill


def test_install_copies_skill(tmp_path, monkeypatch):
    monkeypatch.setenv("TREM_SKILLS_DIR", str(tmp_path))

    def fake_clone(source, tmp):
        from pathlib import Path as _Path

        (_Path(tmp) / "trem").mkdir(parents=True)
        (_Path(tmp) / "trem" / "SKILL.md").write_text("# trem\n")

    out = skill.install("https://example.invalid/skills", _clone=fake_clone)
    assert out.read_text() == "# trem\n"
    assert out.parent.name == "trem"


def test_install_rejects_missing_skill(tmp_path):
    with pytest.raises(skill.SkillError, match="skill not found"):
        skill.install(
            "https://example.invalid/skills", dest=tmp_path / "s", _clone=lambda s, t: None
        )


def test_default_dest_honors_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TREM_SKILLS_DIR", str(tmp_path / "skills"))
    assert skill.default_dest() == tmp_path / "skills" / "trem"
