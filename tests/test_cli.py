from trem.cli import main


def test_doctor_reports_no_providers(capsys):
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "no providers configured" in out


def test_runner_stubs_exit_nonzero(capsys):
    assert main(["run"]) == 2
    assert "not implemented in phase 1" in capsys.readouterr().err
