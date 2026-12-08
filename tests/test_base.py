import pytest

from trem.adapters import base
from trem.adapters.base import AdapterError


def test_retry_succeeds_eventually(monkeypatch):
    calls = []
    sleeps = []

    def fake(argv, stdin=None):
        calls.append(argv)
        if len(calls) < 3:
            raise AdapterError("flaky")

    monkeypatch.setattr(base, "run_step", fake)
    base.run_with_retry(["colab", "exec"], None, attempts=4, backoff_s=7, _sleep=sleeps.append)
    assert len(calls) == 3
    assert sleeps == [7, 7]


def test_retry_exhausts(monkeypatch):
    calls = []

    def fake(argv, stdin=None):
        calls.append(argv)
        raise AdapterError("down")

    monkeypatch.setattr(base, "run_step", fake)
    with pytest.raises(AdapterError):
        base.run_with_retry(["colab", "exec"], None, attempts=3, backoff_s=5, _sleep=lambda s: None)
    assert len(calls) == 3
