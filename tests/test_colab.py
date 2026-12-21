import subprocess
from pathlib import Path

import pytest

from trem import job
from trem.adapters import colab
from trem.adapters.base import AdapterError


def spec(**kw):
    base = {"run_cmd": "python train.py --seed {seed} --out {out}"}
    return job.validate({**base, **kw})


def test_gpu_sequence_is_exact(tmp_path, monkeypatch):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    (tmp_path / "requirements.txt").write_text("torch\n")
    monkeypatch.chdir(tmp_path)
    s = job.validate(
        {
            "accelerator": "gpu-t4",
            "vram_gb": 12,
            "deps": "requirements.txt",
            "artifacts": ["out/weights.bin", "metrics.json"],
            "run_cmd": "python train.py --seed {seed} --out {out}",
        }
    )
    seq = colab.build_run_steps(s, "t4", script=script, seed=7, session="s1")
    assert seq.remote_dir == "/content/trem_runs/s1"
    argvs = [step.argv for step in seq.steps]
    assert argvs[0] == ["colab", "new", "-s", "s1", "--gpu", "T4"]
    assert argvs[1] == ["colab", "exec", "-s", "s1"]
    assert "makedirs" in (seq.steps[1].stdin or "")
    assert argvs[2] == ["colab", "install", "-s", "s1", "-r", "requirements.txt"]
    assert argvs[3] == [
        "colab",
        "upload",
        "-s",
        "s1",
        str(script),
        "/content/trem_runs/s1/train.py",
    ]
    assert argvs[4] == ["colab", "exec", "-s", "s1"]
    assert [s.desc for s in seq.steps] == [
        "provision session",
        "make remote dir",
        "install deps",
        "upload script",
        "execute script",
    ]
    assert [s.idempotent for s in seq.steps] == [False, True, True, True, False]
    assert "--seed" in seq.launcher and "'7'" in seq.launcher
    assert "/content/trem_runs/s1/out" in seq.launcher
    assert "sys.argv = ['train.py', '--seed', '7', '--out', '/content/trem_runs/s1/out']" in (
        seq.launcher
    )
    assert "_trem_ns = runpy.run_path" in seq.launcher
    assert "os.chdir" not in seq.launcher
    assert "sys.path.insert" not in seq.launcher


def test_cpu_has_no_device_flag(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    seq = colab.build_run_steps(spec(), "cpu", script=script, seed=1, session="s")
    assert seq.steps[0].argv == ["colab", "new", "-s", "s"]


def test_tpu_uses_versioned_flag(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    seq = colab.build_run_steps(spec(accelerator="tpu"), "tpu", script=script, seed=1, session="s")
    assert seq.steps[0].argv == ["colab", "new", "-s", "s", "--tpu", "v6e1"]


def test_unknown_placeholder_rejected():
    with pytest.raises(job.JobError, match="placeholder"):
        job.validate({"run_cmd": "python train.py --seed {seed} --lr {lr}"})


def test_build_run_steps_bad_placeholder_is_adapter_error(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    spec = job.JobSpec(run_cmd="python train.py --seed {seed} {}")
    with pytest.raises(AdapterError, match="placeholder"):
        colab.build_run_steps(spec, "cpu", script=script, seed=1, session="s")


def test_build_run_steps_exotic_placeholder_is_adapter_error(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    spec = job.JobSpec(run_cmd="python train.py --seed {seed} {out.foo}")
    with pytest.raises(AdapterError, match="placeholder"):
        colab.build_run_steps(spec, "cpu", script=script, seed=1, session="s")


def test_build_run_steps_missing_deps_rejected(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    spec = job.validate(
        {"deps": "missing-requirements.txt", "run_cmd": "python train.py --seed {seed}"}
    )
    with pytest.raises(AdapterError, match="deps not found"):
        colab.build_run_steps(spec, "cpu", script=script, seed=1, session="s")


def test_multifile_uploads_inputs_and_enters_dir(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "sub").mkdir(parents=True)
    (project / "helper.py").write_text("x = 1\n")
    (project / "sub" / "loader.py").write_text("y = 2\n")
    script = project / "train.py"
    script.write_text("print('hi')\n")
    config = project / "job.yaml"
    config.write_text(
        "inputs:\n  - helper.py\n  - sub/loader.py\n"
        'run_cmd: "python train.py --seed {seed} --out {out}"\n'
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    s = job.load(config)
    seq = colab.build_run_steps(s, "cpu", script=script, seed=7, session="s1")
    assert [step.desc for step in seq.steps] == [
        "provision session",
        "make remote dir",
        "upload script",
        "upload input helper.py",
        "upload input sub/loader.py",
        "execute script",
    ]
    uploads = [step for step in seq.steps if step.desc.startswith("upload input")]
    assert [u.idempotent for u in uploads] == [True, True]
    assert uploads[0].argv == [
        "colab",
        "upload",
        "-s",
        "s1",
        str((project / "helper.py").resolve()),
        "/content/trem_runs/s1/helper.py",
    ]
    assert uploads[1].argv == [
        "colab",
        "upload",
        "-s",
        "s1",
        str((project / "sub" / "loader.py").resolve()),
        "/content/trem_runs/s1/sub/loader.py",
    ]
    mkdir_stdin = seq.steps[1].stdin or ""
    assert "for path in" in mkdir_stdin
    assert "'/content/trem_runs/s1'" in mkdir_stdin
    assert "'/content/trem_runs/s1/sub'" in mkdir_stdin
    assert "sys.path.insert(0, '/content/trem_runs/s1')" in seq.launcher
    assert "os.chdir('/content/trem_runs/s1')" in seq.launcher
    assert seq.launcher.startswith("import os\nimport runpy\nimport sys\n")


def test_build_run_steps_missing_input_rejected(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    spec = job.JobSpec(inputs=[job.Input(local=str(tmp_path / "nope.py"), remote="nope.py")])
    with pytest.raises(AdapterError, match="input not found: nope.py"):
        colab.build_run_steps(spec, "cpu", script=script, seed=1, session="s")


def test_build_run_steps_input_collides_with_script_name(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    helper = tmp_path / "helper.py"
    helper.write_text("x = 1\n")
    spec = job.JobSpec(inputs=[job.Input(local=str(helper), remote="train.py")])
    with pytest.raises(AdapterError, match="conflicts with the script name"):
        colab.build_run_steps(spec, "cpu", script=script, seed=1, session="s")


def test_load_resolves_relative_deps_for_colab(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "requirements.txt").write_text("torch\n")
    config = project / "job.yaml"
    config.write_text('deps: requirements.txt\nrun_cmd: "python train.py --seed {seed}"\n')
    script = project / "train.py"
    script.write_text("print('hi')\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    spec = job.load(config)
    assert Path(spec.deps) == (project / "requirements.txt").resolve()
    seq = colab.build_run_steps(spec, "cpu", script=script, seed=1, session="s")
    assert any(step.argv[1] == "install" for step in seq.steps)


def test_collect_steps_download_each_artifact(tmp_path):
    steps = colab.build_collect_steps("s1", "/content/trem_runs/s1", ["a.bin"], tmp_path)
    assert steps[0].argv == [
        "colab",
        "download",
        "-s",
        "s1",
        "/content/trem_runs/s1/a.bin",
        str(tmp_path / "a.bin"),
    ]
    assert steps[-1].argv[:3] == ["colab", "log", "-s"]


def test_collect_steps_stay_under_run_dir(tmp_path):
    s = spec(artifacts=["out/metrics.json", "metrics.json", "weights/"])
    run_dir = tmp_path / "runs" / "r1"
    steps = colab.build_collect_steps("s1", "/content/trem_runs/s1", s.artifacts, run_dir)
    targets = [Path(step.argv[-1]) for step in steps]
    assert len(targets) == len(s.artifacts) + 1
    for target in targets:
        assert target.resolve().is_relative_to(run_dir.resolve())


def test_collect_steps_retry_policy(tmp_path):
    steps = colab.build_collect_steps("s1", "/content/trem_runs/s1", ["a.bin", "b.bin"], tmp_path)
    downloads, log = steps[:-1], steps[-1]
    assert [(step.idempotent, step.artifact) for step in downloads] == [
        (False, "a.bin"),
        (False, "b.bin"),
    ]
    assert log.idempotent is True
    assert log.artifact is None


def test_stop_step(tmp_path):
    assert colab.build_stop_step("s1").argv == ["colab", "stop", "-s", "s1"]


def test_probe_missing_binary(monkeypatch):
    monkeypatch.setenv("TREM_COLAB_BIN", "colab-missing-xyz")
    result = colab.probe()
    assert result["available"] is False


def test_probe_success(monkeypatch):
    monkeypatch.setenv("TREM_COLAB_BIN", "colab")
    monkeypatch.setattr(colab, "find_binary", lambda _: "/bin/colab")

    def fake_run(argv, **kw):
        if argv[-1] == "version":
            return subprocess.CompletedProcess(argv, 0, stdout="1.2.3\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="[]\n", stderr="")

    monkeypatch.setattr(colab.subprocess, "run", fake_run)
    result = colab.probe()
    assert result == {"available": True, "version": "1.2.3"}


def test_quota_parses_balance(monkeypatch):
    monkeypatch.setattr(colab, "find_binary", lambda _: "/bin/colab")
    out = "Current balance: 10.23 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
    assert colab.quota(_run=lambda: out) == {
        "available": True,
        "balance_cu": 10.23,
        "rate_cu_per_h": 0.0,
    }


def test_quota_rejects_garbage(monkeypatch):
    monkeypatch.setattr(colab, "find_binary", lambda _: "/bin/colab")
    assert colab.quota(_run=lambda: "nothing useful here")["available"] is False


def test_quota_rejects_non_numeric_balance(monkeypatch):
    monkeypatch.setattr(colab, "find_binary", lambda _: "/bin/colab")
    result = colab.quota(_run=lambda: "Current balance: ...\nUsage rate: 0.00/hr\n")
    assert result == {"available": False, "reason": "unrecognized usage output"}


def test_quota_rejects_non_numeric_rate(monkeypatch):
    monkeypatch.setattr(colab, "find_binary", lambda _: "/bin/colab")
    result = colab.quota(_run=lambda: "Current balance: 10.23\nUsage rate: .../hr\n")
    assert result == {"available": False, "reason": "unrecognized usage output"}
