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
