import json

import pytest

import trem.cli as cli_mod
from trem import ledger
from trem.adapters.base import AdapterError
from trem.cli import main


def project(tmp_path):
    (tmp_path / "train.py").write_text("print('hi')\n")
    config = tmp_path / "job.yaml"
    config.write_text(
        'accelerator: none\nartifacts: ["metrics.json"]\n'
        'run_cmd: "python train.py --seed {seed}"\n'
    )
    return config


def test_run_collects_and_finishes(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    calls = []
    monkeypatch.setattr(
        cli_mod.base_mod, "run_step", lambda argv, stdin=None: calls.append(argv) or None
    )
    runs = tmp_path / "runs"
    assert (
        main(
            [
                "run",
                "--config",
                str(config),
                "--script",
                str(tmp_path / "train.py"),
                "--seed",
                "7",
                "--yes",
                "--runs-dir",
                str(runs),
            ]
        )
        == 0
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    assert ledger.load(runs, run_id).status == "done"
    manifest = json.loads((runs / run_id / "manifest.json").read_text())
    assert manifest["seed"] == 7 and manifest["run"] == run_id
    assert calls[-1][-2:] == ["-s", run_id] and calls[-1][-3] == "stop"
    assert any("session_log.md" in " ".join(a) for a in calls)


def test_run_needs_yes(tmp_path, capsys):
    config = project(tmp_path)
    assert (
        main(
            ["run", "--config", str(config), "--script", str(tmp_path / "train.py"), "--seed", "7"]
        )
        == 2
    )


def test_run_kaggle_not_available(tmp_path, capsys):
    config = project(tmp_path)
    assert (
        main(
            [
                "run",
                "--config",
                str(config),
                "--script",
                str(tmp_path / "train.py"),
                "--seed",
                "7",
                "--yes",
                "--provider",
                "kaggle",
            ]
        )
        == 2
    )
    assert "not available yet" in capsys.readouterr().err


def test_run_failure_marks_failed(tmp_path, monkeypatch):
    config = project(tmp_path)

    def fake(argv, stdin=None):
        if argv[1] == "exec":
            raise AdapterError("boom")

    monkeypatch.setattr(cli_mod.base_mod, "run_step", fake)
    runs = tmp_path / "runs"
    assert (
        main(
            [
                "run",
                "--config",
                str(config),
                "--script",
                str(tmp_path / "train.py"),
                "--seed",
                "7",
                "--yes",
                "--runs-dir",
                str(runs),
            ]
        )
        == 1
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    assert ledger.load(runs, run_id).status == "failed"


def test_status_and_fetch(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    monkeypatch.setattr(cli_mod.base_mod, "run_step", lambda argv, stdin=None: None)
    runs = tmp_path / "runs"
    main(
        [
            "run",
            "--config",
            str(config),
            "--script",
            str(tmp_path / "train.py"),
            "--seed",
            "7",
            "--yes",
            "--runs-dir",
            str(runs),
        ]
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    assert main(["status", run_id, "--runs-dir", str(runs)]) == 0
    assert "status=done" in capsys.readouterr().out
    out = tmp_path / "again"
    assert (
        main(
            [
                "fetch",
                run_id,
                "--config",
                str(config),
                "--out",
                str(out),
                "--runs-dir",
                str(runs),
            ]
        )
        == 0
    )
    assert (out / "manifest.json").exists()


def test_status_unknown_run(tmp_path, capsys):
    assert main(["status", "nope", "--runs-dir", str(tmp_path)]) == 1


def test_missing_config(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["run"])
