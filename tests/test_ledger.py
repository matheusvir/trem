import re

import pytest

from trem import ledger


def test_create_avoids_colliding_ids(monkeypatch, tmp_path):
    monkeypatch.setattr(ledger.secrets, "token_hex", lambda n: "abcdef01")
    first = ledger.create(tmp_path, spec_hash="a", seed=1, provider="colab", machine="cpu")
    second = ledger.create(tmp_path, spec_hash="b", seed=2, provider="colab", machine="cpu")
    assert first.id != second.id
    loaded_first = ledger.load(tmp_path, first.id)
    loaded_second = ledger.load(tmp_path, second.id)
    assert loaded_first.id == first.id
    assert loaded_second.id == second.id
    assert loaded_first.spec_hash == "a"
    assert loaded_second.spec_hash == "b"


def test_create_id_format(tmp_path):
    run = ledger.create(tmp_path, spec_hash="abc", seed=1, provider="colab", machine="cpu")
    assert re.match(r"^\d{8}-\d{6}-[0-9a-f]{8}(-\d+)?$", run.id)


def test_create_and_reload(tmp_path):
    run = ledger.create(tmp_path, spec_hash="abc", seed=7, provider="colab", machine="t4")
    assert run.status == "queued"
    same = ledger.load(tmp_path, run.id)
    assert same == run


def test_update_status(tmp_path):
    run = ledger.create(tmp_path, spec_hash="abc", seed=7, provider="colab", machine="t4")
    updated = ledger.update(tmp_path, run.id, status="running")
    assert updated.status == "running"
    assert ledger.load(tmp_path, run.id).status == "running"


def test_update_rejects_bad_field(tmp_path):
    run = ledger.create(tmp_path, spec_hash="abc", seed=7, provider="colab", machine="t4")
    with pytest.raises(KeyError):
        ledger.update(tmp_path, run.id, nope=1)
    with pytest.raises(KeyError):
        ledger.update(tmp_path, run.id, id="other")


def test_update_rejects_bad_status(tmp_path):
    run = ledger.create(tmp_path, spec_hash="abc", seed=7, provider="colab", machine="t4")
    with pytest.raises(ValueError):
        ledger.update(tmp_path, run.id, status="flying")
