import json
import subprocess

import pytest

import trem.cli as cli_mod
from trem import ledger
from trem.adapters.base import AdapterError
from trem.cli import main


@pytest.fixture(autouse=True)
def _fast_tool_probe(monkeypatch):
    # The real colab/kaggle binaries can be slow to start; tool capture is
    # covered in test_manifest. Git capture stays real here.
    monkeypatch.setattr(cli_mod.manifest_mod, "_first_line", lambda argv: "unknown")


@pytest.fixture(autouse=True)
def _offline_providers(monkeypatch):
    # No real probes/quota calls: individual tests override what they need.
    monkeypatch.setattr(
        cli_mod.colab_mod, "probe", lambda: {"available": False, "reason": "test offline"}
    )
    monkeypatch.setattr(
        cli_mod.kaggle_mod, "probe", lambda: {"available": False, "reason": "test offline"}
    )
    monkeypatch.setattr(cli_mod.kaggle_mod, "quota", lambda: {"available": False})
    monkeypatch.setattr(cli_mod.colab_mod, "quota", lambda: {"available": False})


def colab_up(monkeypatch):
    monkeypatch.setattr(cli_mod.colab_mod, "probe", lambda: {"available": True})
    monkeypatch.setattr(
        cli_mod.colab_mod,
        "quota",
        lambda: {"available": True, "balance_cu": 10.0, "rate_cu_per_h": 0.0},
    )


def kaggle_up(monkeypatch):
    monkeypatch.setattr(
        cli_mod.kaggle_mod,
        "quota",
        lambda: {
            "available": True,
            "resources": {"GPU": {"used": "0h", "remaining": "30h", "total": "30h"}},
        },
    )


def project(tmp_path):
    (tmp_path / "train.py").write_text("print('hi')\n")
    config = tmp_path / "job.yaml"
    config.write_text(
        'accelerator: none\nsize: light\nartifacts: ["metrics.json"]\n'
        'run_cmd: "python train.py --seed {seed}"\n'
    )
    return config


def test_run_collects_and_finishes(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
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


def test_run_with_inputs_uploads_input(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
    (tmp_path / "train.py").write_text("print('hi')\n")
    (tmp_path / "helper.py").write_text("x = 1\n")
    config = tmp_path / "job.yaml"
    config.write_text(
        'accelerator: none\nsize: light\nartifacts: ["metrics.json"]\n'
        "inputs:\n  - helper.py\n"
        'run_cmd: "python train.py --seed {seed}"\n'
    )
    calls = []
    monkeypatch.setattr(
        cli_mod.base_mod, "run_step", lambda argv, stdin=None: calls.append((argv, stdin)) or None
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
    upload_idx = next(
        i
        for i, (argv, _) in enumerate(calls)
        if len(argv) > 5 and argv[1] == "upload" and argv[4].endswith("helper.py")
    )
    exec_idx = next(
        i
        for i, (argv, stdin) in enumerate(calls)
        if len(argv) > 1 and argv[1] == "exec" and stdin and "runpy" in stdin
    )
    assert upload_idx < exec_idx
    assert calls[upload_idx][0][5] == f"/content/trem_runs/{run_id}/helper.py"


def test_run_rejects_long_before_probing(tmp_path, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise AssertionError("chain refusal must short-circuit before probing")

    monkeypatch.setattr(cli_mod.colab_mod, "probe", boom)
    monkeypatch.setattr(cli_mod.kaggle_mod, "quota", boom)
    monkeypatch.setattr(cli_mod.kaggle_mod, "probe", boom)
    (tmp_path / "train.py").write_text("print('hi')\n")
    config = tmp_path / "job.yaml"
    config.write_text('size: long\nrun_cmd: "python train.py --seed {seed}"\n')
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
                str(tmp_path / "runs"),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "no placement" in err
    assert "reaches the 12h" in err
    assert "size: light" in err


def test_manifest_failure_does_not_abort_colab_run(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
    config = project(tmp_path)
    calls = []
    monkeypatch.setattr(
        cli_mod.base_mod, "run_step", lambda argv, stdin=None: calls.append(argv) or None
    )

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cli_mod.manifest_mod, "write", boom)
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
    assert any(argv[1] == "stop" for argv in calls if len(argv) > 1)
    assert "manifest not written" in capsys.readouterr().err


def test_manifest_type_error_does_not_abort_colab_run(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
    config = project(tmp_path)
    calls = []
    monkeypatch.setattr(
        cli_mod.base_mod, "run_step", lambda argv, stdin=None: calls.append(argv) or None
    )

    def boom(*args, **kwargs):
        raise TypeError("argument after ** must be a mapping")

    monkeypatch.setattr(cli_mod.manifest_mod, "write", boom)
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
    assert any(argv[1] == "stop" for argv in calls if len(argv) > 1)
    assert "manifest not written" in capsys.readouterr().err


def test_create_failure_is_exit_2(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
    config = project(tmp_path)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cli_mod.ledger_mod, "create", boom)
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
        == 2
    )
    assert "cannot create run" in capsys.readouterr().err
    assert not runs.exists()


def test_run_needs_yes(tmp_path, capsys):
    config = project(tmp_path)
    assert (
        main(
            ["run", "--config", str(config), "--script", str(tmp_path / "train.py"), "--seed", "7"]
        )
        == 2
    )


def test_run_missing_binary_fails_closed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        cli_mod.colab_mod,
        "probe",
        lambda: {"available": False, "reason": "binary not found: colab", "missing_binary": True},
    )
    config = project(tmp_path)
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
    assert not runs.exists()
    err = capsys.readouterr().err
    assert "no placement" in err
    assert "binary not found" in err


def test_run_bad_placeholder_fails_before_ledger(tmp_path, capsys):
    (tmp_path / "train.py").write_text("print('hi')\n")
    config = tmp_path / "job.yaml"
    config.write_text('run_cmd: "python train.py --seed {seed} {}"\n')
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
        == 2
    )
    assert not runs.exists()
    err = capsys.readouterr().err
    assert "placeholder" in err
    assert "Traceback" not in err


def test_run_non_utf8_config_is_exit_2(tmp_path, capsys):
    (tmp_path / "train.py").write_text("print('hi')\n")
    config = tmp_path / "job.yaml"
    config.write_bytes(b"\xff\xfe\x00")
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
        == 2
    )
    assert not runs.exists()
    assert "Traceback" not in capsys.readouterr().err


def test_fetch_missing_config_is_exit_2(tmp_path, capsys):
    runs = tmp_path / "runs"
    run = ledger.create(runs, spec_hash="x", seed=1, provider="colab", machine="cpu")
    ledger.update(runs, run.id, remote_ref=run.id, remote_dir=f"/content/trem_runs/{run.id}")
    assert (
        main(
            [
                "fetch",
                run.id,
                "--config",
                str(tmp_path / "missing.yaml"),
                "--runs-dir",
                str(runs),
            ]
        )
        == 2
    )
    assert "Traceback" not in capsys.readouterr().err


def test_run_provider_kaggle_skips_colab_probe(tmp_path, monkeypatch, capsys):
    colab_calls = []

    def colab_probe():
        colab_calls.append(1)
        return {"available": True}

    monkeypatch.setattr(cli_mod.colab_mod, "probe", colab_probe)
    kaggle_up(monkeypatch)
    monkeypatch.setattr(cli_mod.kaggle_mod, "oauth_username", lambda: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "push", lambda kernel_dir: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "wait", lambda ref, **kw: "KernelWorkerStatus.COMPLETE")
    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", lambda ref, out: None)
    config = project(tmp_path)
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
                "--provider",
                "kaggle",
                "--runs-dir",
                str(runs),
            ]
        )
        == 0
    )
    assert colab_calls == []


def test_run_provider_kaggle_runs_kernel(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    kaggle_up(monkeypatch)
    monkeypatch.setattr(cli_mod.kaggle_mod, "oauth_username", lambda: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "push", lambda kernel_dir: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "wait", lambda ref, **kw: "KernelWorkerStatus.COMPLETE")
    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", lambda ref, out: None)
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
                "--provider",
                "kaggle",
                "--runs-dir",
                str(runs),
            ]
        )
        == 0
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    run = ledger.load(runs, run_id)
    assert run.status == "done"
    assert run.remote_ref == f"trem-{run_id}"
    assert (runs / run_id / "kernel" / "kernel-metadata.json").exists()


def test_run_marks_kernel_error_failed(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    kaggle_up(monkeypatch)
    monkeypatch.setattr(cli_mod.kaggle_mod, "oauth_username", lambda: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "push", lambda kernel_dir: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "wait", lambda ref, **kw: "KernelWorkerStatus.ERROR")
    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", lambda ref, out: None)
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
                "--provider",
                "kaggle",
                "--runs-dir",
                str(runs),
            ]
        )
        == 1
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    run = ledger.load(runs, run_id)
    assert run.status == "failed"
    assert (runs / run_id / "manifest.json").exists()


def test_run_kaggle_wait_timeout_stays_running(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    kaggle_up(monkeypatch)
    monkeypatch.setattr(cli_mod.kaggle_mod, "oauth_username", lambda: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "push", lambda kernel_dir: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", lambda ref, out: None)

    def timeout(ref, **kw):
        seen.append(kw)
        raise cli_mod.kaggle_mod.WaitTimeout("KernelWorkerStatus.RUNNING still queued")

    seen = []
    monkeypatch.setattr(cli_mod.kaggle_mod, "wait", timeout)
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
                "--provider",
                "kaggle",
                "--wait-timeout",
                "5",
                "--runs-dir",
                str(runs),
            ]
        )
        == 124
    )
    assert seen and seen[0].get("timeout_s") == 5
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    assert ledger.load(runs, run_id).status == "running"
    assert not (runs / run_id / "manifest.json").exists()
    err = capsys.readouterr().err
    assert "trem fetch" in err
    assert run_id in err
    assert "last status: KernelWorkerStatus.RUNNING still queued" in err


def test_run_failure_marks_failed(tmp_path, monkeypatch):
    colab_up(monkeypatch)
    config = project(tmp_path)

    def fake(argv, stdin=None):
        if argv[1] == "exec" and stdin and "runpy" in stdin:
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
    colab_up(monkeypatch)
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


def test_ensure_local_dirs_creates_nested(tmp_path):
    from trem.cli import _ensure_local_dirs

    _ensure_local_dirs(tmp_path / "run", ["out/weights.bin", "metrics.json"])
    assert (tmp_path / "run" / "out").is_dir()


def test_fetch_colab_download_needs_dirs_ready(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
    config = project(tmp_path)
    runs = tmp_path / "runs"

    def writing_fake(argv, stdin=None):
        if argv[1] == "download":
            from pathlib import Path as _Path

            _Path(argv[-1]).write_text("{}")

    monkeypatch.setattr(cli_mod.base_mod, "run_step", writing_fake)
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
    out = tmp_path / "fresh"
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
    assert (out / "metrics.json").exists()


def test_run_refuses_when_provider_down(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        cli_mod.colab_mod, "probe", lambda: {"available": False, "reason": "no auth"}
    )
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
                "--runs-dir",
                str(tmp_path / "runs"),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "no placement" in err
    assert "no auth" in err


def test_fetch_kaggle_run(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    kaggle_up(monkeypatch)
    monkeypatch.setattr(cli_mod.kaggle_mod, "oauth_username", lambda: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "push", lambda kernel_dir: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "wait", lambda ref, **kw: "KernelWorkerStatus.COMPLETE")
    monkeypatch.setattr(
        cli_mod.kaggle_mod,
        "live_status",
        lambda ref: 'matheusvir/trem-x has status "KernelWorkerStatus.COMPLETE"',
    )
    fetched = []
    monkeypatch.setattr(
        cli_mod.kaggle_mod, "fetch", lambda ref, out: fetched.append((ref, str(out)))
    )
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
            "--provider",
            "kaggle",
            "--runs-dir",
            str(runs),
        ]
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    out = tmp_path / "again"
    assert (
        main(["fetch", run_id, "--config", str(config), "--out", str(out), "--runs-dir", str(runs)])
        == 0
    )
    assert fetched[-1] == (f"trem-{run_id}", str(out))
    assert main(["status", "nope", "--runs-dir", str(tmp_path)]) == 1


def _kaggle_run(tmp_path):
    runs = tmp_path / "runs"
    run = ledger.create(runs, spec_hash="x", seed=7, provider="kaggle", machine="GPU")
    ledger.update(runs, run.id, remote_ref="matheusvir/trem-x", status="done")
    return runs, run.id


def test_fetch_kaggle_success(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    runs, run_id = _kaggle_run(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", lambda ref, out: None)
    monkeypatch.setattr(
        cli_mod.kaggle_mod,
        "live_status",
        lambda ref: 'matheusvir/trem-x has status "KernelWorkerStatus.COMPLETE"',
    )
    code = main(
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
    assert code == 0
    assert (out / "manifest.json").exists()
    captured = capsys.readouterr()
    assert "artifacts in" in captured.out


def test_fetch_kaggle_error_verdict_exits_nonzero(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    runs, run_id = _kaggle_run(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", lambda ref, out: None)
    monkeypatch.setattr(
        cli_mod.kaggle_mod,
        "live_status",
        lambda ref: 'matheusvir/trem-x has status "KernelWorkerStatus.ERROR"',
    )
    code = main(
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
    assert code == 1
    err = capsys.readouterr().err
    assert "kernel failed remotely" in err
    assert "Traceback" not in err
    assert (out / "manifest.json").exists()


def test_fetch_kaggle_unparseable_status_exits_nonzero(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    runs, run_id = _kaggle_run(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", lambda ref, out: None)
    monkeypatch.setattr(
        cli_mod.kaggle_mod,
        "live_status",
        lambda ref: "no status line here",
    )
    code = main(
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
    assert code == 1
    err = capsys.readouterr().err
    assert "cannot parse kernel status" in err
    assert "Traceback" not in err
    assert (out / "manifest.json").exists()


def test_fetch_kaggle_status_unreachable_fails_closed(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    runs, run_id = _kaggle_run(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", lambda ref, out: None)

    def boom(ref):
        raise AdapterError("status down")

    monkeypatch.setattr(cli_mod.kaggle_mod, "live_status", boom)
    code = main(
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
    assert code == 1
    err = capsys.readouterr().err
    assert "cannot read kernel status" in err
    assert "Traceback" not in err
    assert (out / "manifest.json").exists()


def test_fetch_kaggle_running_verdict_exits_nonzero(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    runs, run_id = _kaggle_run(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", lambda ref, out: None)
    monkeypatch.setattr(
        cli_mod.kaggle_mod,
        "live_status",
        lambda ref: 'matheusvir/trem-x has status "KernelWorkerStatus.RUNNING"',
    )
    code = main(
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
    assert code == 1
    err = capsys.readouterr().err
    assert "still running" in err
    assert "Traceback" not in err


def test_partial_artifacts_still_finish(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
    (tmp_path / "train.py").write_text("print('hi')\n")
    config = tmp_path / "job.yaml"
    config.write_text(
        'accelerator: none\nsize: light\nartifacts: ["a.json", "b.json"]\n'
        'run_cmd: "python train.py --seed {seed}"\n'
    )
    calls = []

    def fake(argv, stdin=None):
        calls.append(argv)
        if argv[1] == "download" and argv[4].endswith("b.json"):
            raise AdapterError("missing remote file")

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
        == 0
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    assert ledger.load(runs, run_id).status == "done"
    manifest = json.loads((runs / run_id / "manifest.json").read_text())
    assert manifest["artifacts"] == ["a.json"]
    assert "b.json" in capsys.readouterr().err


def test_interrupt_stops_session(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
    config = project(tmp_path)
    calls = []

    def fake(argv, stdin=None):
        calls.append(argv)
        if argv[1] == "exec" and stdin and "runpy" in stdin:
            raise KeyboardInterrupt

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
        == 130
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    assert ledger.load(runs, run_id).status == "running"
    assert any(argv[1] == "stop" for argv in calls if len(argv) > 1)
    err = capsys.readouterr().err
    assert f"colab stop -s {run_id}" in err
    assert f"trem stop {run_id}" in err
    assert "stopped" in err


def test_interrupt_during_final_stop_leaves_running(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
    config = project(tmp_path)

    def fake(argv, stdin=None):
        if argv[1] == "stop":
            raise KeyboardInterrupt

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
        == 130
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    assert ledger.load(runs, run_id).status == "running"
    err = capsys.readouterr().err
    assert f"colab stop -s {run_id}" in err
    assert f"trem stop {run_id}" in err
    assert "Traceback" not in err


def test_fetch_zero_landed_exits_one_but_keeps_manifest(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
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

    def fail_downloads(argv, stdin=None):
        if argv[1] == "download":
            raise AdapterError("gone")

    monkeypatch.setattr(cli_mod.base_mod, "run_step", fail_downloads)
    out = tmp_path / "out"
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
        == 1
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["artifacts"] == []


def test_interrupt_with_keep_skips_stop(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
    config = project(tmp_path)
    calls = []

    def fake(argv, stdin=None):
        calls.append(argv)
        if argv[1] == "exec" and stdin and "runpy" in stdin:
            raise KeyboardInterrupt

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
                "--keep",
                "--runs-dir",
                str(runs),
            ]
        )
        == 130
    )
    assert not any(argv[1] == "stop" for argv in calls if len(argv) > 1)


def test_stop_colab_run_issues_stop(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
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
    calls = []
    monkeypatch.setattr(cli_mod.base_mod, "run_step", lambda argv, stdin=None: calls.append(argv))
    assert main(["stop", run_id, "--runs-dir", str(runs)]) == 0
    assert calls[-1] == ["colab", "stop", "-s", run_id]
    assert ledger.load(runs, run_id).status == "done"


def test_stop_colab_run_without_session(tmp_path, monkeypatch, capsys):
    runs = tmp_path / "runs"
    run = ledger.create(runs, spec_hash="x", seed=1, provider="colab", machine="cpu")
    ledger.update(runs, run.id, status="running")
    calls = []
    monkeypatch.setattr(cli_mod.base_mod, "run_step", lambda argv, stdin=None: calls.append(argv))
    assert main(["stop", run.id, "--runs-dir", str(runs)]) == 0
    assert calls == [["colab", "stop", "-s", run.id]]
    assert run.id in capsys.readouterr().out


def test_stop_kaggle_run_explains(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    kaggle_up(monkeypatch)
    monkeypatch.setattr(cli_mod.kaggle_mod, "oauth_username", lambda: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "push", lambda kernel_dir: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "wait", lambda ref, **kw: "KernelWorkerStatus.COMPLETE")
    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", lambda ref, out: None)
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
            "--provider",
            "kaggle",
            "--runs-dir",
            str(runs),
        ]
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    calls = []
    monkeypatch.setattr(cli_mod.base_mod, "run_step", lambda argv, stdin=None: calls.append(argv))
    assert main(["stop", run_id, "--runs-dir", str(runs)]) == 0
    assert calls == []
    assert "kaggle" in capsys.readouterr().err.lower()


def test_stop_unknown_run(tmp_path, capsys):
    assert main(["stop", "nope", "--runs-dir", str(tmp_path / "runs")]) == 1
    assert "unknown run" in capsys.readouterr().err


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def test_run_captures_git_env_at_dispatch(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "train.py").write_text("print('hi')\n")
    (repo / "job.yaml").write_text('size: light\nrun_cmd: "python train.py --seed {seed}"\n')
    _git(repo, "init")
    _git(repo, "add", ".")
    _git(
        repo,
        "-c",
        "user.email=t@t",
        "-c",
        "user.name=t",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "base",
    )
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()

    colab_up(monkeypatch)
    monkeypatch.setattr(cli_mod.base_mod, "run_step", lambda argv, stdin=None: None)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    runs = tmp_path / "runs"
    args = [
        "run",
        "--config",
        str(repo / "job.yaml"),
        "--script",
        str(repo / "train.py"),
        "--seed",
        "7",
        "--yes",
        "--runs-dir",
        str(runs),
    ]

    (repo / "train.py").write_text("print('dirty')\n")
    before = {p.name for p in runs.iterdir()} if runs.exists() else set()
    assert main(args) == 0
    dirty_id = ({p.name for p in runs.iterdir()} - before).pop()
    dirty = json.loads((runs / dirty_id / "manifest.json").read_text())
    assert dirty["git_sha"] == head
    assert dirty["git_dirty"] is True
    assert set(dirty["tools"]) == {"trem", "colab", "kaggle"}

    _git(repo, "checkout", "--", "train.py")
    before = {p.name for p in runs.iterdir()}
    assert main(args) == 0
    clean_id = ({p.name for p in runs.iterdir()} - before).pop()
    clean = json.loads((runs / clean_id / "manifest.json").read_text())
    assert clean["git_sha"] == head
    assert clean["git_dirty"] is False


def test_fetch_keeps_stored_env_fields(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    run = ledger.create(
        runs,
        spec_hash="x",
        seed=1,
        provider="colab",
        machine="cpu",
        git_sha="feedface",
        git_dirty=True,
        tool_versions={"trem": "0.0.1", "colab": "unknown", "kaggle": "unknown"},
    )
    ledger.update(runs, run.id, remote_ref=run.id, remote_dir=f"/content/trem_runs/{run.id}")
    config = tmp_path / "job.yaml"
    config.write_text('size: light\nrun_cmd: "python train.py --seed {seed}"\n')
    monkeypatch.setattr(cli_mod.base_mod, "run_step", lambda argv, stdin=None: None)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    out = tmp_path / "out"
    assert (
        main(
            [
                "fetch",
                run.id,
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
    data = json.loads((out / "manifest.json").read_text())
    assert data["git_sha"] == "feedface"
    assert data["git_dirty"] is True
    assert data["tools"] == {"trem": "0.0.1", "colab": "unknown", "kaggle": "unknown"}


def test_missing_config(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["run"])


def test_skill_install(tmp_path, monkeypatch, capsys):
    import trem.cli as cli_mod

    def fake_clone(source, tmp):
        from pathlib import Path as _Path

        (_Path(tmp) / "trem").mkdir(parents=True)
        (_Path(tmp) / "trem" / "SKILL.md").write_text("# trem\n")

    monkeypatch.setattr(cli_mod.skill_mod, "install", lambda s, d: tmp_path / "SKILL.md")
    assert main(["skill", "install"]) == 0


def test_skill_install_write_failure_exits_2(monkeypatch, capsys):
    def boom(source, dest):
        raise OSError("readonly")

    monkeypatch.setattr(cli_mod.skill_mod, "install", boom)
    assert main(["skill", "install"]) == 2
    err = capsys.readouterr().err
    assert "cannot install skill" in err
    assert "Traceback" not in err


def test_fetch_colab_local_prep_failure_exits_2(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    runs = tmp_path / "runs"
    run = ledger.create(runs, spec_hash="x", seed=1, provider="colab", machine="cpu")
    ledger.update(runs, run.id, remote_ref=run.id, remote_dir=f"/content/trem_runs/{run.id}")

    def boom(argv, stdin=None):
        raise AssertionError("download must not run when the output dir is unwritable")

    monkeypatch.setattr(cli_mod.base_mod, "run_step", boom)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir")
    out = blocker / "out"
    assert (
        main(
            [
                "fetch",
                run.id,
                "--config",
                str(config),
                "--out",
                str(out),
                "--runs-dir",
                str(runs),
            ]
        )
        == 2
    )
    err = capsys.readouterr().err
    assert "cannot write artifacts" in err
    assert "Traceback" not in err


def test_fetch_manifest_write_failure_exits_2_keeps_artifacts(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    runs = tmp_path / "runs"
    run = ledger.create(runs, spec_hash="x", seed=1, provider="colab", machine="cpu")
    ledger.update(
        runs, run.id, remote_ref=run.id, remote_dir=f"/content/trem_runs/{run.id}", status="done"
    )

    def writing_fake(argv, stdin=None):
        if argv[1] == "download":
            from pathlib import Path as _Path

            _Path(argv[-1]).write_text("{}")

    monkeypatch.setattr(cli_mod.base_mod, "run_step", writing_fake)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cli_mod.manifest_mod, "write", boom)
    out = tmp_path / "out"
    assert (
        main(
            [
                "fetch",
                run.id,
                "--config",
                str(config),
                "--out",
                str(out),
                "--runs-dir",
                str(runs),
            ]
        )
        == 2
    )
    err = capsys.readouterr().err
    assert "manifest not written" in err
    assert "Traceback" not in err
    assert (out / "metrics.json").exists()
    assert ledger.load(runs, run.id).status == "done"


def test_fetch_kaggle_manifest_write_failure_exits_2_keeps_artifacts(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    runs = tmp_path / "runs"
    run = ledger.create(runs, spec_hash="x", seed=1, provider="kaggle", machine="gpu")
    ledger.update(runs, run.id, remote_ref=f"trem-{run.id}", status="done")

    def fake_fetch(ref, out):
        from pathlib import Path as _Path

        _Path(out, "metrics.json").write_text("{}")

    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", fake_fetch)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cli_mod.manifest_mod, "write", boom)
    out = tmp_path / "out"
    assert (
        main(
            [
                "fetch",
                run.id,
                "--config",
                str(config),
                "--out",
                str(out),
                "--runs-dir",
                str(runs),
            ]
        )
        == 2
    )
    err = capsys.readouterr().err
    assert "manifest not written" in err
    assert "Traceback" not in err
    assert len(err.splitlines()) == 1
    assert (out / "metrics.json").exists()
    assert not (out / "manifest.json").exists()
    assert ledger.load(runs, run.id).status == "done"


def test_fetch_kaggle_local_prep_failure_exits_2(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    runs = tmp_path / "runs"
    run = ledger.create(runs, spec_hash="x", seed=1, provider="kaggle", machine="gpu")
    ledger.update(runs, run.id, remote_ref=f"trem-{run.id}")

    def boom(ref, out):
        raise AssertionError("fetch must not run when the output dir is unwritable")

    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", boom)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir")
    out = blocker / "out"
    assert (
        main(
            [
                "fetch",
                run.id,
                "--config",
                str(config),
                "--out",
                str(out),
                "--runs-dir",
                str(runs),
            ]
        )
        == 2
    )
    err = capsys.readouterr().err
    assert "cannot write artifacts" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("keep", [False, True])
def test_run_colab_local_prep_failure_keeps_running(tmp_path, monkeypatch, capsys, keep):
    colab_up(monkeypatch)
    config = project(tmp_path)
    calls = []
    monkeypatch.setattr(
        cli_mod.base_mod, "run_step", lambda argv, stdin=None: calls.append(argv) or None
    )

    def boom(*args, **kwargs):
        raise OSError("readonly")

    monkeypatch.setattr(cli_mod, "_ensure_local_dirs", boom)
    runs = tmp_path / "runs"
    args = [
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
    if keep:
        args.append("--keep")
    assert main(args) == 2
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    assert ledger.load(runs, run_id).status == "running"
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert run_id in err
    assert f"trem fetch {run_id}" in err
    if keep:
        assert not any(argv[1] == "stop" for argv in calls if len(argv) > 1)
    else:
        assert calls[-1] == ["colab", "stop", "-s", run_id]


def test_run_colab_local_prep_failure_warns_when_stop_fails(tmp_path, monkeypatch, capsys):
    colab_up(monkeypatch)
    config = project(tmp_path)

    def fake_run_step(argv, stdin=None):
        if len(argv) > 1 and argv[1] == "stop":
            raise AdapterError("stop down")

    monkeypatch.setattr(cli_mod.base_mod, "run_step", fake_run_step)

    def boom(*args, **kwargs):
        raise OSError("readonly")

    monkeypatch.setattr(cli_mod, "_ensure_local_dirs", boom)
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
        == 2
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "may still be running" in err
    assert f"trem stop {run_id}" in err
    assert ledger.load(runs, run_id).status == "running"


def test_run_kaggle_kernel_write_failure_exits_2(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    kaggle_up(monkeypatch)
    monkeypatch.setattr(cli_mod.kaggle_mod, "oauth_username", lambda: None)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cli_mod.kaggle_mod, "build_kernel_dir", boom)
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
                "--provider",
                "kaggle",
                "--runs-dir",
                str(runs),
            ]
        )
        == 2
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    assert ledger.load(runs, run_id).status == "failed"
    err = capsys.readouterr().err
    assert "cannot write kernel bundle" in err
    assert "disk full" in err
    assert "Traceback" not in err


def test_run_kaggle_local_prep_failure_keeps_running(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    kaggle_up(monkeypatch)
    monkeypatch.setattr(cli_mod.kaggle_mod, "oauth_username", lambda: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "push", lambda kernel_dir: None)
    monkeypatch.setattr(cli_mod.kaggle_mod, "wait", lambda ref, **kw: "KernelWorkerStatus.COMPLETE")

    def boom_fetch(ref, out):
        raise AssertionError("fetch must not run when the output dir is unwritable")

    monkeypatch.setattr(cli_mod.kaggle_mod, "fetch", boom_fetch)

    def boom(*args, **kwargs):
        raise OSError("readonly")

    monkeypatch.setattr(cli_mod, "_ensure_local_dirs", boom)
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
                "--provider",
                "kaggle",
                "--runs-dir",
                str(runs),
            ]
        )
        == 2
    )
    run_id = next(p for p in runs.iterdir() if p.is_dir()).name
    assert ledger.load(runs, run_id).status == "running"
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert run_id in err
    assert f"trem fetch {run_id}" in err
