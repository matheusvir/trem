from trem import ledger, manifest


def test_manifest_records_run(tmp_path):
    run = ledger.create(tmp_path, spec_hash="abc123", seed=7, provider="colab", machine="t4")
    out = manifest.write(tmp_path / run.id, run=run, artifacts=["metrics.json"])
    assert out.name == "manifest.json"
    assert out.read_text().find('"seed": 7') != -1


def test_manifest_creates_parent(tmp_path):
    run = ledger.create(tmp_path, spec_hash="abc123", seed=7, provider="colab", machine="t4")
    out = manifest.write(tmp_path / "fresh" / "dir", run=run, artifacts=[])
    assert out.exists()
