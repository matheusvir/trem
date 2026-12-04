from trem.cli import main


def test_doctor_reports_no_providers(capsys):
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "no providers configured" in out


def test_stub_commands_exit_nonzero(capsys):
    assert main(["plan"]) == 2
