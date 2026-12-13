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


def test_plan_requires_config():
    import pytest

    with pytest.raises(SystemExit) as exc:
        main(["plan"])
    assert exc.value.code == 2
