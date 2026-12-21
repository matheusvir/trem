import base64
import json

import pytest

from trem import job
from trem.adapters import kaggle
from trem.adapters.base import AdapterError


def spec(**kw):
    base = {"run_cmd": "python train.py --seed {seed} --out {out}"}
    return job.validate({**base, **kw})


def test_bundle_is_pushable(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    bundle = kaggle.build_kernel_dir(
        spec(accelerator="gpu-t4", vram_gb=12),
        "t4",
        script=script,
        seed=7,
        session="s1",
        kernel_dir=tmp_path / "kernel",
        username="user1",
    )
    assert bundle["slug"] == "trem-s1"
    assert bundle["ref"] == "user1/trem-s1"
    metadata = json.loads((tmp_path / "kernel" / "kernel-metadata.json").read_text())
    assert metadata["code_file"] == "trem_main.py"
    assert metadata["kernel_type"] == "script"
    assert metadata["enable_gpu"] is True
    assert metadata["enable_internet"] is False
    assert (tmp_path / "kernel" / "train.py").exists() is False
    main = (tmp_path / "kernel" / "trem_main.py").read_text()
    assert "'7'" in main and "/kaggle/working" in main
    assert "sys.argv = ['train.py', '--seed', '7', '--out', '/kaggle/working']" in main
    assert "print('hi')" in main
    assert "_trem_ns = exec(compile(_trem_source" in main
    assert "base64" not in main
    assert "sys.path" not in main


def test_bundle_cpu_no_gpu_no_internet(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle, "oauth_username", lambda: None)
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    kaggle.build_kernel_dir(
        spec(), "cpu", script=script, seed=1, session="s", kernel_dir=tmp_path / "k", username=None
    )
    metadata = json.loads((tmp_path / "k" / "kernel-metadata.json").read_text())
    assert metadata["enable_gpu"] is False
    assert metadata["id"] == "trem-s"


def test_bundle_tpu_only_colab_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle, "oauth_username", lambda: None)
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    with pytest.raises(AdapterError, match="colab"):
        kaggle.build_kernel_dir(
            spec(accelerator="tpu"),
            "tpu",
            script=script,
            seed=1,
            session="s",
            kernel_dir=tmp_path / "k",
            username=None,
        )


def test_bundle_owner_from_oauth_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    (tmp_path / "credentials.json").write_text('{"username": "user2"}')
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    bundle = kaggle.build_kernel_dir(
        spec(), "cpu", script=script, seed=1, session="s", kernel_dir=tmp_path / "k", username=None
    )
    assert bundle["ref"] == "user2/trem-s"


def test_bundle_owner_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("TREM_KAGGLE_USER", "user3")
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    bundle = kaggle.build_kernel_dir(
        spec(), "cpu", script=script, seed=1, session="s", kernel_dir=tmp_path / "k", username=None
    )
    assert bundle["ref"] == "user3/trem-s"


def test_bundle_embeds_deps_and_enables_internet(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    (tmp_path / "requirements.txt").write_text(
        "# comment\ntorch>=2\n\n--extra-index-url https://x\njoblib  # inline\n"
    )
    s = spec(deps="requirements.txt")
    import os

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        kaggle.build_kernel_dir(
            s, "cpu", script=script, seed=1, session="s", kernel_dir=tmp_path / "k", username="u"
        )
    finally:
        os.chdir(cwd)
    assert not (tmp_path / "k" / "requirements.txt").exists()
    main = (tmp_path / "k" / "trem_main.py").read_text()
    assert "\"-q\", 'torch>=2', 'joblib'" in main
    assert "extra-index" not in main
    metadata = json.loads((tmp_path / "k" / "kernel-metadata.json").read_text())
    assert metadata["enable_internet"] is True


def test_bundle_with_inputs_embeds_and_materializes(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    helper = tmp_path / "helper.py"
    helper.write_text("VALUE = 21\n")
    loader = tmp_path / "loader.py"
    loader.write_text("def load():\n    return 2\n")
    s = job.JobSpec(
        inputs=[
            job.Input(local=str(helper), remote="helper.py"),
            job.Input(local=str(loader), remote="data/loader.py"),
        ],
        run_cmd="python train.py --seed {seed} --out {out}",
    )
    kernel = tmp_path / "kernel"
    kaggle.build_kernel_dir(
        s, "cpu", script=script, seed=7, session="s1", kernel_dir=kernel, username="u"
    )
    main = (kernel / "trem_main.py").read_text()
    assert base64.b64encode(b"VALUE = 21\n").decode("ascii") in main
    assert base64.b64encode(b"def load():\n    return 2\n").decode("ascii") in main
    assert "os.makedirs" in main
    assert "base64.b64decode" in main
    assert "sys.path.insert(0, os.getcwd())" in main
    assert "'data/loader.py'" in main
    assert not (kernel / "helper.py").exists()
    assert not (kernel / "data").exists()
    assert sorted(p.name for p in kernel.iterdir()) == ["kernel-metadata.json", "trem_main.py"]


def test_bundle_missing_input_rejected(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    s = job.JobSpec(inputs=[job.Input(local=str(tmp_path / "nope.py"), remote="nope.py")])
    with pytest.raises(AdapterError, match="input not found: nope.py"):
        kaggle.build_kernel_dir(
            s, "cpu", script=script, seed=1, session="s", kernel_dir=tmp_path / "k", username="u"
        )


def test_bundle_input_collides_with_script_name(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    helper = tmp_path / "helper.py"
    helper.write_text("x = 1\n")
    s = job.JobSpec(inputs=[job.Input(local=str(helper), remote="train.py")])
    with pytest.raises(AdapterError, match="conflicts with the script name"):
        kaggle.build_kernel_dir(
            s, "cpu", script=script, seed=1, session="s", kernel_dir=tmp_path / "k", username="u"
        )


def test_pip_specs_skips_comments_and_options(tmp_path):
    reqs = tmp_path / "requirements.txt"
    reqs.write_text("# c\nnumpy==1.26  # pinned\n\n-r other.txt\n")
    assert kaggle._pip_specs(reqs) == ["numpy==1.26"]


def test_bundle_missing_script_rejected(tmp_path):
    with pytest.raises(AdapterError, match="script not found"):
        kaggle.build_kernel_dir(
            spec(),
            "cpu",
            script=tmp_path / "nope.py",
            seed=1,
            session="s",
            kernel_dir=tmp_path / "k",
            username="u",
        )


def test_build_kernel_dir_bad_placeholder_is_adapter_error(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    spec = job.JobSpec(run_cmd="python train.py --seed {seed} {}")
    with pytest.raises(AdapterError, match="placeholder"):
        kaggle.build_kernel_dir(
            spec,
            "cpu",
            script=script,
            seed=1,
            session="s",
            kernel_dir=tmp_path / "k",
            username=None,
        )


def test_build_kernel_dir_exotic_placeholder_is_adapter_error(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    spec = job.JobSpec(run_cmd="python train.py --seed {seed} --x {out.foo}")
    with pytest.raises(AdapterError, match="placeholder"):
        kaggle.build_kernel_dir(
            spec,
            "cpu",
            script=script,
            seed=1,
            session="s",
            kernel_dir=tmp_path / "k",
            username=None,
        )


def test_probe_logged_in(monkeypatch):
    monkeypatch.setattr(kaggle, "find_binary", lambda _: "/bin/kaggle")
    assert kaggle.probe(_local=lambda: True, _live=lambda: True) == {"available": True}


def test_probe_no_local_creds(monkeypatch):
    monkeypatch.setattr(kaggle, "find_binary", lambda _: "/bin/kaggle")
    result = kaggle.probe(_local=lambda: False, _live=lambda: True)
    assert result["available"] is False
    assert "kaggle auth login" in result["reason"]


def test_probe_rejected_by_api(monkeypatch):
    monkeypatch.setattr(kaggle, "find_binary", lambda _: "/bin/kaggle")
    result = kaggle.probe(_local=lambda: True, _live=lambda: False)
    assert result["available"] is False
    assert "rejected" in result["reason"]


def test_probe_missing_binary(monkeypatch):
    monkeypatch.setattr(kaggle, "find_binary", lambda _: None)
    assert kaggle.probe()["available"] is False


def test_complete_token_is_terminal_success():
    out = 'Kernel has status "KernelWorkerStatus.COMPLETE"'
    assert kaggle.finished(out) is True
    assert kaggle.succeeded(out) is True


def test_error_token_wins_over_completed_elsewhere():
    out = "KernelWorkerStatus.ERROR\nNote: pip install completed\n"
    assert kaggle.finished(out) is True
    assert kaggle.succeeded(out) is False


def test_running_with_error_warning_is_not_terminal():
    out = "KernelWorkerStatus.RUNNING\nwarning: error in a log line\n"
    assert kaggle.finished(out) is False
    assert kaggle.succeeded(out) is False


def test_cancelled_token_is_terminal_but_not_success():
    out = "KernelWorkerStatus.CANCELLED\n"
    assert kaggle.finished(out) is True
    assert kaggle.succeeded(out) is False


def test_missing_token_is_not_terminal():
    out = "still running, no status line yet\n"
    assert kaggle.finished(out) is False
    assert kaggle.succeeded(out) is False


def test_colon_status_form_still_parses():
    out = "KernelWorkerStatus: COMPLETE"
    assert kaggle.finished(out) is True
    assert kaggle.succeeded(out) is True


def test_lowercase_token_is_normalized():
    out = "KernelWorkerStatus.complete"
    assert kaggle.finished(out) is True
    assert kaggle.succeeded(out) is True


def test_last_status_token_wins_over_stale_running():
    out = "KernelWorkerStatus.RUNNING\nKernelWorkerStatus.COMPLETE\n"
    assert kaggle.finished(out) is True
    assert kaggle.succeeded(out) is True


def test_stale_complete_does_not_win_over_current_running():
    out = "KernelWorkerStatus.COMPLETE\nKernelWorkerStatus.RUNNING\n"
    assert kaggle.finished(out) is False
    assert kaggle.succeeded(out) is False


def test_wait_polls_until_terminal():
    seen = []
    polls = iter(
        [
            "KernelWorkerStatus.RUNNING",
            "KernelWorkerStatus.RUNNING",
            "KernelWorkerStatus.COMPLETE",
        ]
    )
    out = kaggle.wait("u/s", _poll=lambda ref: next(polls), _sleep=seen.append, interval=60)
    assert out == "KernelWorkerStatus.COMPLETE"
    assert seen == [60, 60]


def test_wait_times_out_after_accumulated_intervals():
    polls = []
    sleeps = []

    def poll(ref):
        polls.append(ref)
        return "KernelWorkerStatus.RUNNING"

    with pytest.raises(kaggle.WaitTimeout) as excinfo:
        kaggle.wait("u/s", interval=10, timeout_s=30, _poll=poll, _sleep=sleeps.append)
    assert len(polls) == 4
    assert sleeps == [10, 10, 10]
    assert excinfo.value.last_output == "KernelWorkerStatus.RUNNING"
    assert isinstance(excinfo.value, TimeoutError)


def test_wait_zero_interval_still_reaches_timeout():
    polls = []
    sleeps = []

    def poll(ref):
        polls.append(ref)
        return "KernelWorkerStatus.RUNNING"

    with pytest.raises(kaggle.WaitTimeout):
        kaggle.wait("u/s", interval=0, timeout_s=30, _poll=poll, _sleep=sleeps.append)
    assert len(polls) == 31
    assert sleeps == [1] * 30


def test_wait_terminal_does_not_sleep_past_it():
    seen = []
    polls = iter(
        [
            "KernelWorkerStatus.RUNNING",
            "KernelWorkerStatus.RUNNING",
            "KernelWorkerStatus.COMPLETE",
        ]
    )
    out = kaggle.wait(
        "u/s",
        interval=10,
        timeout_s=30,
        _poll=lambda ref: next(polls),
        _sleep=seen.append,
    )
    assert out == "KernelWorkerStatus.COMPLETE"
    assert seen == [10, 10]


def test_push_uses_kernels_push(tmp_path):
    calls = []
    kaggle.push(tmp_path, runner=lambda argv, stdin=None: calls.append(argv))
    assert calls == [[kaggle._base()[0], "kernels", "push", "-p", str(tmp_path)]]


def test_quota_parses_table(monkeypatch):
    monkeypatch.setattr(kaggle, "find_binary", lambda _: "/bin/kaggle")
    out = (
        "resource  used   remaining  total   refreshAt\n"
        "--------  -----  ---------  ------  ------------------\n"
        "GPU       0.00h  30.00h     30.00h  2026-12-12T00:00:00Z\n"
        "TPU       5.00h  15.00h     20.00h  2026-12-12T00:00:00Z\n"
    )
    result = kaggle.quota(_run=lambda: out)
    assert result["available"] is True
    assert result["resources"]["GPU"]["remaining"] == "30.00h"
    assert result["resources"]["TPU"]["total"] == "20.00h"


def test_quota_rejects_garbage(monkeypatch):
    monkeypatch.setattr(kaggle, "find_binary", lambda _: "/bin/kaggle")
    assert kaggle.quota(_run=lambda: "oops")["available"] is False
