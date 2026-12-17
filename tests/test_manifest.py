import json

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


def test_manifest_writes_run_env_fields(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # non-repo cwd: values must come from the run
    run = ledger.create(
        tmp_path,
        spec_hash="abc123",
        seed=7,
        provider="colab",
        machine="t4",
        git_sha="deadbeef",
        git_dirty=True,
        tool_versions={"trem": "0.0.1", "colab": "1.2.3", "kaggle": "2.0.0"},
    )
    out = manifest.write(tmp_path / run.id, run=run, artifacts=[])
    data = json.loads(out.read_text())
    assert data["git_sha"] == "deadbeef"
    assert data["git"] == "deadbeef"
    assert data["git_dirty"] is True
    assert data["tools"] == {"trem": "0.0.1", "colab": "1.2.3", "kaggle": "2.0.0"}


def test_manifest_write_never_shells_out(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("manifest.write must not run any subprocess")

    monkeypatch.setattr(manifest.subprocess, "run", boom)
    run = ledger.create(
        tmp_path, spec_hash="abc", seed=1, provider="colab", machine="cpu", git_sha="cafe"
    )
    data = json.loads(manifest.write(tmp_path / run.id, run=run, artifacts=[]).read_text())
    assert data["git_sha"] == "cafe"


def test_capture_env_outside_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = manifest.capture_env(tmp_path)
    assert env["git_sha"] == "unknown"
    assert env["git_dirty"] is None
    assert set(env["tool_versions"]) == {"trem", "colab", "kaggle"}


def test_capture_env_uses_given_colab_version(tmp_path, monkeypatch):
    calls = []

    def fake_first_line(argv):
        calls.append(argv)
        return "unknown"

    monkeypatch.setattr(manifest, "_first_line", fake_first_line)
    monkeypatch.setenv("TREM_COLAB_BIN", "colab")
    monkeypatch.setenv("TREM_KAGGLE_BIN", "kaggle")
    env = manifest.capture_env(tmp_path, colab_version="Version: 1.2.3")
    assert env["tool_versions"]["colab"] == "Version: 1.2.3"
    assert calls == [["kaggle", "--version"]]
    assert all(argv[0] != "colab" for argv in calls)


def test_capture_env_ignores_malformed_colab_args(tmp_path, monkeypatch):
    monkeypatch.setenv("TREM_COLAB_ARGS", '"--x')
    monkeypatch.setattr(manifest, "_run", lambda argv, cwd: None)
    env = manifest.capture_env(tmp_path)
    assert set(env["tool_versions"]) == {"trem", "colab", "kaggle"}
    assert env["tool_versions"]["colab"] == "unknown"
    assert env["git_sha"] == "unknown"
    assert env["git_dirty"] is None
