import json
import re
import threading
from datetime import datetime

import pytest

from trem import ledger


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 17, 12, 0, 0, tzinfo=tz)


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
    assert run.git_dirty is None
    assert run.tool_versions == {}


def test_load_rejects_mismatched_id(tmp_path):
    run_dir = tmp_path / "old"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "id": "../../evil",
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
    with pytest.raises(ledger.CorruptRun):
        ledger.load(tmp_path, "old")


def test_create_avoids_colliding_ids(monkeypatch, tmp_path):
    monkeypatch.setattr(ledger, "datetime", _FrozenDatetime)
    monkeypatch.setattr(ledger.secrets, "token_hex", lambda n: "abcdef01")
    first = ledger.create(tmp_path, spec_hash="a", seed=1, provider="colab", machine="cpu")
    second = ledger.create(tmp_path, spec_hash="b", seed=2, provider="colab", machine="cpu")
    assert first.id != second.id
    assert second.id.endswith("-1")
    loaded_first = ledger.load(tmp_path, first.id)
    loaded_second = ledger.load(tmp_path, second.id)
    assert loaded_first.id == first.id
    assert loaded_second.id == second.id
    assert loaded_first.spec_hash == "a"
    assert loaded_second.spec_hash == "b"


@pytest.mark.parametrize(
    "bad_id",
    ["../../x", "../x", "/abs/path", "a/b", "..", ".", "", "a\\b", "a\x00b", None],
)
def test_invalid_run_id_rejected_without_touching_filesystem(tmp_path, bad_id):
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "run.json"
    sentinel.write_text(
        json.dumps(
            {
                "id": "outside",
                "spec_hash": "abc",
                "seed": 1,
                "provider": "colab",
                "machine": "cpu",
            }
        )
    )
    original = sentinel.read_text()
    runs_dir = tmp_path / "runs"
    assert issubclass(ledger.InvalidRunId, ValueError)
    with pytest.raises(ledger.InvalidRunId):
        ledger.load(runs_dir, bad_id)
    with pytest.raises(ledger.InvalidRunId):
        ledger.update(runs_dir, bad_id, status="running")
    assert not runs_dir.exists()
    assert sentinel.read_text() == original


def test_suffixed_generated_id_loads_and_updates(monkeypatch, tmp_path):
    monkeypatch.setattr(ledger, "datetime", _FrozenDatetime)
    monkeypatch.setattr(ledger.secrets, "token_hex", lambda n: "abcdef01")
    first = ledger.create(tmp_path, spec_hash="a", seed=1, provider="colab", machine="cpu")
    second = ledger.create(tmp_path, spec_hash="b", seed=2, provider="colab", machine="cpu")
    assert second.id == f"{first.id}-1"
    updated = ledger.update(tmp_path, second.id, status="running")
    assert updated.id == second.id
    assert updated.status == "running"
    assert ledger.load(tmp_path, second.id).status == "running"


def test_create_exhausts_id_attempts(monkeypatch, tmp_path):
    monkeypatch.setattr(ledger, "datetime", _FrozenDatetime)
    monkeypatch.setattr(ledger.secrets, "token_hex", lambda n: "abcdef01")
    ids = [
        ledger.create(tmp_path, spec_hash="x", seed=i, provider="colab", machine="cpu").id
        for i in range(10)
    ]
    assert len(set(ids)) == 10
    assert ids[0].endswith("abcdef01")
    assert ids[-1].endswith("-9")
    with pytest.raises(RuntimeError, match="could not allocate"):
        ledger.create(tmp_path, spec_hash="x", seed=11, provider="colab", machine="cpu")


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


def test_load_corrupt_json_raises_corrupt_run(tmp_path):
    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    (run_dir / "run.json").write_text("{not json")
    with pytest.raises(ledger.CorruptRun):
        ledger.load(tmp_path, "r1")


def test_load_wrong_shape_raises_corrupt_run(tmp_path):
    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    (run_dir / "run.json").write_text("[]")
    with pytest.raises(ledger.CorruptRun):
        ledger.load(tmp_path, "r1")


def test_load_missing_file_stays_oserror(tmp_path):
    with pytest.raises(OSError):
        ledger.load(tmp_path, "missing")


def test_write_leaves_no_temp_files(tmp_path):
    run = ledger.create(tmp_path, spec_hash="abc", seed=7, provider="colab", machine="t4")
    ledger.update(tmp_path, run.id, status="running")
    assert list((tmp_path / run.id).glob("*.tmp*")) == []


def test_load_non_utf8_raises_corrupt_run(tmp_path):
    run_dir = tmp_path / "bad"
    run_dir.mkdir()
    (run_dir / "run.json").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ledger.CorruptRun):
        ledger.load(tmp_path, "bad")


def test_failed_write_leaves_no_temp_file(tmp_path, monkeypatch):
    run = ledger.create(tmp_path, spec_hash="abc", seed=7, provider="colab", machine="t4")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(ledger.os, "replace", boom)
    with pytest.raises(OSError):
        ledger._write(tmp_path, run)
    assert list((tmp_path / run.id).glob("run.json.tmp.*")) == []


def test_concurrent_same_process_writes_stay_valid(tmp_path):
    run = ledger.create(tmp_path, spec_hash="abc", seed=7, provider="colab", machine="t4")
    errors = []

    def worker(status):
        try:
            for _ in range(50):
                ledger.update(tmp_path, run.id, status=status)
        except (ValueError, OSError) as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=("running",)),
        threading.Thread(target=worker, args=("done",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert ledger.load(tmp_path, run.id).status in ("running", "done")


def test_concurrent_reads_never_see_partial_writes(tmp_path):
    run = ledger.create(tmp_path, spec_hash="abc", seed=7, provider="colab", machine="t4")
    stop = threading.Event()
    errors = []

    def writer():
        i = 0
        while not stop.is_set():
            ledger.update(tmp_path, run.id, status="running" if i % 2 else "done")
            i += 1

    def reader():
        for _ in range(200):
            try:
                loaded = ledger.load(tmp_path, run.id)
                assert loaded.id == run.id
            except (ValueError, OSError) as exc:
                errors.append(exc)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        reader()
    finally:
        stop.set()
        thread.join()
    assert errors == []
