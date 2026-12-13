import json

import pytest

from trem import ledger


def test_old_run_json_loads_with_env_defaults(tmp_path):
    run_dir = tmp_path / "old"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "id": "old",
                "spec_hash": "abc",
                "seed": 1,
                "provider": "colab",
                "machine": "cpu",
                "remote_ref": "",
                "remote_dir": "",
                "status": "queued",
                "submitted_at": "",
                "finished_at": "",
            }
        )
    )
    run = ledger.load(tmp_path, "old")
    assert run.git_sha == "unknown"
    assert run.git_dirty is False
    assert run.tool_versions == {}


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
