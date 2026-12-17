import trem.cli as cli_mod
from trem.cli import main


def write(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(body)
    return p


KAGGLE_UP = {
    "available": True,
    "resources": {"GPU": {"used": "0h", "remaining": "30h", "total": "30h"}},
}


def patch_providers(monkeypatch, *, colab=None, kaggle=None, kaggle_probe=None, colab_quota=None):
    monkeypatch.setattr(cli_mod.colab_mod, "probe", lambda: colab or {"available": True})
    monkeypatch.setattr(
        cli_mod.colab_mod,
        "quota",
        lambda: colab_quota or {"available": True, "balance_cu": 10.0, "rate_cu_per_h": 0.0},
    )
    monkeypatch.setattr(cli_mod.kaggle_mod, "quota", lambda: kaggle or KAGGLE_UP)
    monkeypatch.setattr(
        cli_mod.kaggle_mod,
        "probe",
        lambda: kaggle_probe or {"available": False, "reason": "no auth"},
    )


def test_analyze_reports_kind(tmp_path, capsys):
    script = write(tmp_path, "t.py", "import torch\n")
    assert main(["analyze", str(script)]) == 0
    assert "kind=gpu" in capsys.readouterr().out


def test_analyze_draft_validates(tmp_path, capsys):
    script = write(tmp_path, "train.py", "import torch\n")
    draft = tmp_path / "job.yaml"
    assert main(["analyze", str(script), "--draft", str(draft)]) == 0
    assert draft.exists()


def test_plan_cpu_colab(tmp_path, monkeypatch, capsys):
    patch_providers(monkeypatch)
    config = write(tmp_path, "job.yaml", 'size: light\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config)]) == 0
    assert "provider=colab machine=cpu" in capsys.readouterr().out


def test_plan_falls_through_with_flag(tmp_path, monkeypatch, capsys):
    patch_providers(monkeypatch)
    config = write(
        tmp_path,
        "job.yaml",
        'accelerator: gpu-t4\nvram_gb: 12\nsize: light\nrun_cmd: "python t.py --seed {seed}"\n',
    )
    assert main(["plan", "--config", str(config), "--no-colab"]) == 0
    assert "provider=kaggle machine=t4" in capsys.readouterr().out


def test_plan_rejects_long(tmp_path, monkeypatch, capsys):
    patch_providers(monkeypatch)
    config = write(tmp_path, "job.yaml", 'size: long\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config)]) == 1
    assert "no placement" in capsys.readouterr().err


def test_plan_only_kaggle_configured(tmp_path, monkeypatch, capsys):
    patch_providers(monkeypatch, colab={"available": False, "reason": "no auth"})
    config = write(tmp_path, "job.yaml", 'size: light\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config)]) == 0
    assert "provider=kaggle machine=cpu" in capsys.readouterr().out


def test_plan_binary_not_found_uses_static(tmp_path, monkeypatch, capsys):
    patch_providers(
        monkeypatch,
        colab={"available": False, "reason": "binary not found: colab", "missing_binary": True},
        kaggle={"available": False, "reason": "binary not found: kaggle", "missing_binary": True},
    )
    config = write(tmp_path, "job.yaml", 'size: light\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config)]) == 0
    captured = capsys.readouterr()
    assert "provider=colab machine=cpu" in captured.out
    assert "assuming availability from static table" in captured.err


def test_plan_offline_skips_probes(tmp_path, monkeypatch, capsys):
    def boom():
        raise AssertionError("probe must not run with --offline")

    monkeypatch.setattr(cli_mod.colab_mod, "probe", boom)
    monkeypatch.setattr(cli_mod.kaggle_mod, "quota", boom)
    monkeypatch.setattr(cli_mod.kaggle_mod, "probe", boom)
    config = write(tmp_path, "job.yaml", 'size: light\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config), "--offline"]) == 0
    assert "not checked" in capsys.readouterr().err


def test_plan_calls_kaggle_quota_once(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli_mod.colab_mod, "probe", lambda: {"available": True})
    monkeypatch.setattr(
        cli_mod.colab_mod,
        "quota",
        lambda: {"available": True, "balance_cu": 10.0, "rate_cu_per_h": 0.0},
    )

    def quota():
        calls.append(1)
        return KAGGLE_UP

    monkeypatch.setattr(cli_mod.kaggle_mod, "quota", quota)
    config = write(tmp_path, "job.yaml", 'size: light\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config)]) == 0
    assert len(calls) == 1


def test_plan_warns_on_exhausted_colab_balance(tmp_path, monkeypatch, capsys):
    patch_providers(
        monkeypatch,
        colab_quota={"available": True, "balance_cu": 0.0, "rate_cu_per_h": 0.0},
    )
    config = write(tmp_path, "job.yaml", 'size: light\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config)]) == 0
    captured = capsys.readouterr()
    assert "provider=colab" in captured.out
    assert "balance" in captured.err
    assert "exhausted" in captured.err


def test_plan_tpu_colab_only(tmp_path, monkeypatch, capsys):
    patch_providers(monkeypatch)
    config = write(
        tmp_path,
        "job.yaml",
        'accelerator: tpu\nsize: light\nrun_cmd: "python t.py --seed {seed}"\n',
    )
    assert main(["plan", "--config", str(config)]) == 0
    assert "provider=colab machine=tpu" in capsys.readouterr().out
    patch_providers(monkeypatch, colab={"available": False, "reason": "no auth"})
    assert main(["plan", "--config", str(config)]) == 1
    assert "tpu not offered" in capsys.readouterr().err


def test_plan_a100_only_kaggle_not_offered(tmp_path, monkeypatch, capsys):
    patch_providers(monkeypatch, colab={"available": False, "reason": "no auth"})
    config = write(
        tmp_path,
        "job.yaml",
        'accelerator: gpu-a100\nvram_gb: 40\nsize: light\nrun_cmd: "python t.py --seed {seed}"\n',
    )
    assert main(["plan", "--config", str(config)]) == 1
    err = capsys.readouterr().err
    assert "kaggle" in err
    assert "a100 not offered" in err


def test_plan_chain_refusal_teaches_remedy(tmp_path, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise AssertionError("chain refusal must short-circuit before probing")

    monkeypatch.setattr(cli_mod.colab_mod, "probe", boom)
    monkeypatch.setattr(cli_mod.kaggle_mod, "quota", boom)
    config = write(tmp_path, "job.yaml", 'size: long\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config)]) == 1
    err = capsys.readouterr().err
    assert "reaches the 12h" in err
    assert "size: light" in err


def test_plan_kaggle_unavailable_reports_probe_reason(tmp_path, monkeypatch, capsys):
    patch_providers(
        monkeypatch,
        colab={"available": False, "reason": "no auth"},
        kaggle={"available": False, "reason": "quota check failed"},
        kaggle_probe={"available": False, "reason": "not logged in (run `kaggle auth login`)"},
    )
    config = write(tmp_path, "job.yaml", 'size: light\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config)]) == 1
    assert "not logged in" in capsys.readouterr().err


def test_plan_kaggle_quota_unreadable_uses_probe(tmp_path, monkeypatch, capsys):
    patch_providers(
        monkeypatch,
        colab={"available": False, "reason": "no auth"},
        kaggle={"available": False, "reason": "unrecognized quota output"},
        kaggle_probe={"available": True},
    )
    config = write(tmp_path, "job.yaml", 'size: light\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config)]) == 0
    captured = capsys.readouterr()
    assert "provider=kaggle machine=cpu" in captured.out
    assert "quota" in captured.err


def test_build_availability_does_not_mark_excluded_available(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli_mod.colab_mod, "probe", lambda: calls.append("colab") or {"available": True}
    )
    monkeypatch.setattr(
        cli_mod.kaggle_mod,
        "quota",
        lambda: {
            "available": True,
            "resources": {"GPU": {"used": "0h", "remaining": "30h", "total": "30h"}},
        },
    )
    availability, _ = cli_mod._build_availability(exclude=("colab",))
    assert calls == []
    assert "colab" not in availability
    assert availability["kaggle"]["available"] is True


def test_job_init(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["job", "init"]) == 0
    assert (tmp_path / "job.yaml").exists()


def test_plan_malformed_yaml_is_exit_2(tmp_path, capsys):
    config = write(tmp_path, "job.yaml", "artifacts: [a, b\n")
    assert main(["plan", "--config", str(config)]) == 2
    err = capsys.readouterr().err
    assert "invalid job" in err
    assert "Traceback" not in err


def test_plan_bad_run_cmd_is_exit_2(tmp_path, capsys):
    config = write(tmp_path, "job.yaml", 'run_cmd: "python t.py --seed {seed} {}"\n')
    assert main(["plan", "--config", str(config)]) == 2
    err = capsys.readouterr().err
    assert "placeholder" in err
    assert "Traceback" not in err


def test_analyze_missing_script_is_exit_2(tmp_path, capsys):
    assert main(["analyze", str(tmp_path / "nope.py")]) == 2
    err = capsys.readouterr().err
    assert "not found" in err
    assert "Traceback" not in err


def test_analyze_draft_existing_keeps_file(tmp_path, capsys):
    script = write(tmp_path, "train.py", "import torch\n")
    draft = write(tmp_path, "job.yaml", "original\n")
    assert main(["analyze", str(script), "--draft", str(draft)]) == 2
    assert draft.read_text() == "original\n"
    err = capsys.readouterr().err
    assert "Traceback" not in err


def test_plan_missing_config_is_exit_2(tmp_path, capsys):
    assert main(["plan", "--config", str(tmp_path / "missing.yaml")]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_plan_config_directory_is_exit_2(tmp_path, capsys):
    assert main(["plan", "--config", str(tmp_path)]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_plan_non_utf8_config_is_exit_2(tmp_path, capsys):
    config = tmp_path / "job.yaml"
    config.write_bytes(b"\xff\xfe\x00")
    assert main(["plan", "--config", str(config)]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_analyze_directory_is_exit_2(tmp_path, capsys):
    assert main(["analyze", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "cannot read script" in err
    assert "Traceback" not in err


def test_analyze_non_utf8_script_is_exit_2(tmp_path, capsys):
    script = tmp_path / "train.py"
    script.write_bytes(b"\xff\xfe\x00")
    assert main(["analyze", str(script)]) == 2
    err = capsys.readouterr().err
    assert "cannot read script" in err
    assert "Traceback" not in err


def test_analyze_draft_missing_parent_is_exit_2(tmp_path, capsys):
    script = write(tmp_path, "train.py", "import torch\n")
    draft = tmp_path / "missing" / "job.yaml"
    assert main(["analyze", str(script), "--draft", str(draft)]) == 2
    assert not draft.exists()
    assert "Traceback" not in capsys.readouterr().err


def test_job_init_missing_parent_is_exit_2(tmp_path, capsys):
    target = tmp_path / "missing" / "job.yaml"
    assert main(["job", "init", str(target)]) == 2
    assert not target.exists()
    assert "Traceback" not in capsys.readouterr().err


def test_plan_requires_config():
    import pytest

    with pytest.raises(SystemExit) as exc:
        main(["plan"])
    assert exc.value.code == 2
