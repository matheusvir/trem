import pytest

from trem.cli import main


def test_doctor_reports_provider_state(capsys, monkeypatch):
    import trem.cli as cli_mod

    monkeypatch.setattr(cli_mod.colab_mod, "probe", lambda: {"available": False, "reason": "nope"})
    monkeypatch.setattr(
        cli_mod.kaggle_mod, "probe", lambda: {"available": False, "reason": "no creds"}
    )
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "colab: unavailable (nope)" in out
    assert "kaggle: unavailable (no creds)" in out


def test_doctor_json(capsys, monkeypatch):
    import json

    import trem.cli as cli_mod

    monkeypatch.setattr(cli_mod.colab_mod, "probe", lambda: {"available": True})
    monkeypatch.setattr(cli_mod.kaggle_mod, "probe", lambda: {"available": True})
    assert main(["doctor", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["colab"] == {"available": True}


def test_safe_update_surfaces_invalid_status(tmp_path):
    import trem.cli as cli_mod
    from trem import ledger

    run = ledger.create(tmp_path, spec_hash="x", seed=1, provider="colab", machine="cpu")
    with pytest.raises(ValueError):
        cli_mod._safe_update(tmp_path, run.id, status="flying")


def test_load_run_or_falls_back_on_non_utf8(tmp_path):
    import trem.cli as cli_mod
    from trem import ledger

    runs = tmp_path / "runs"
    run_dir = runs / "bad"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_bytes(b"\xff\xfe\x00")
    fallback = ledger.Run(id="bad", spec_hash="x", seed=1, provider="colab", machine="cpu")
    assert cli_mod._load_run_or(runs, "bad", fallback) is fallback


def _corrupt_run(tmp_path):
    runs = tmp_path / "runs"
    run_dir = runs / "rid"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text("{not json")
    return runs


def test_status_corrupt_ledger_exits_1(capsys, tmp_path):
    runs = _corrupt_run(tmp_path)
    assert main(["status", "rid", "--runs-dir", str(runs)]) == 1
    err = capsys.readouterr().err
    assert "unknown run" in err
    assert "Traceback" not in err


def test_stop_corrupt_ledger_exits_1(capsys, tmp_path):
    runs = _corrupt_run(tmp_path)
    assert main(["stop", "rid", "--runs-dir", str(runs)]) == 1
    err = capsys.readouterr().err
    assert "unknown run" in err
    assert "Traceback" not in err


def test_fetch_corrupt_ledger_exits_1(capsys, tmp_path):
    runs = _corrupt_run(tmp_path)
    config = tmp_path / "job.yaml"
    assert main(["fetch", "rid", "--config", str(config), "--runs-dir", str(runs)]) == 1
    err = capsys.readouterr().err
    assert "unknown run" in err
    assert "Traceback" not in err


def test_fetch_mismatched_run_id_exits_1_without_writing_outside(capsys, tmp_path):
    runs = tmp_path / "outer" / "runs"
    run_dir = runs / "old"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        '{"id": "../../evil", "spec_hash": "abc", "seed": 1, "provider": "colab", "machine": "cpu"}\n'
    )
    config = tmp_path / "job.yaml"
    assert main(["fetch", "old", "--config", str(config), "--runs-dir", str(runs)]) == 1
    err = capsys.readouterr().err
    assert "unknown run" in err
    assert "Traceback" not in err
    assert not (tmp_path / "evil").exists()


@pytest.mark.parametrize("command", ["status", "stop", "fetch"])
def test_invalid_run_id_exits_1_without_traceback(capsys, tmp_path, command):
    runs = tmp_path / "outer" / "runs"
    runs.mkdir(parents=True)
    planted = tmp_path / "anything" / "run.json"
    planted.parent.mkdir(parents=True)
    sentinel = (
        '{"id": "anything", "spec_hash": "abc", "seed": 1, "provider": "colab", "machine": "cpu"}\n'
    )
    planted.write_text(sentinel)

    if command == "fetch":
        args = [
            command,
            "../../anything",
            "--config",
            str(tmp_path / "job.yaml"),
            "--runs-dir",
            str(runs),
        ]
    else:
        args = [command, "../../anything", "--runs-dir", str(runs)]
    assert main(args) == 1
    captured = capsys.readouterr()
    assert "unknown run" in captured.err
    assert "Traceback" not in captured.err
    assert planted.read_text() == sentinel
    assert list(runs.iterdir()) == []


def test_quota_reports_both_providers(capsys, monkeypatch):
    import trem.cli as cli_mod

    monkeypatch.setattr(
        cli_mod.colab_mod,
        "quota",
        lambda: {"available": True, "balance_cu": 10.0, "rate_cu_per_h": 0.0},
    )
    monkeypatch.setattr(
        cli_mod.kaggle_mod,
        "quota",
        lambda: {
            "available": True,
            "resources": {"GPU": {"used": "0", "remaining": "30h", "total": "30h"}},
        },
    )
    assert main(["quota"]) == 0
    out = capsys.readouterr().out
    assert "colab: balance 10.0 CU" in out
    assert "kaggle GPU: 30h remaining of 30h" in out


def test_readme_and_skill_document_real_commands():
    import argparse
    import re
    from pathlib import Path

    from trem.cli import build_parser

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()

    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    section = readme.split("## Commands", 1)[1].split("\n## ", 1)[0]
    for command in sub.choices:
        assert re.search(rf"^trem {re.escape(command)}\b", section, re.MULTILINE), command

    for path in (
        root / "README.md",
        root / "skills" / "trem" / "SKILL.md",
        root / "src" / "trem" / "skill_data" / "SKILL.md",
    ):
        assert "--follow" not in path.read_text(), path
