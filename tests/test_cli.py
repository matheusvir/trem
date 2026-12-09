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
