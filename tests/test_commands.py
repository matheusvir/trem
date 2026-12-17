from trem.cli import main


def write(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(body)
    return p


def test_analyze_reports_kind(tmp_path, capsys):
    script = write(tmp_path, "t.py", "import torch\n")
    assert main(["analyze", str(script)]) == 0
    assert "kind=gpu" in capsys.readouterr().out


def test_analyze_draft_validates(tmp_path, capsys):
    script = write(tmp_path, "train.py", "import torch\n")
    draft = tmp_path / "job.yaml"
    assert main(["analyze", str(script), "--draft", str(draft)]) == 0
    assert draft.exists()


def test_plan_cpu_colab(tmp_path, capsys):
    config = write(tmp_path, "job.yaml", 'size: light\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config)]) == 0
    assert "provider=colab machine=cpu" in capsys.readouterr().out


def test_plan_falls_through_with_flag(tmp_path, capsys):
    config = write(
        tmp_path,
        "job.yaml",
        'accelerator: gpu-t4\nvram_gb: 12\nsize: light\nrun_cmd: "python t.py --seed {seed}"\n',
    )
    assert main(["plan", "--config", str(config), "--no-colab"]) == 0
    assert "provider=kaggle machine=t4" in capsys.readouterr().out


def test_plan_rejects_long(tmp_path, capsys):
    config = write(tmp_path, "job.yaml", 'size: long\nrun_cmd: "python t.py --seed {seed}"\n')
    assert main(["plan", "--config", str(config)]) == 1
    assert "no placement" in capsys.readouterr().err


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
