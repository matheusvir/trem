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
