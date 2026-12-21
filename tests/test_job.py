import re
from pathlib import Path

import pytest

from trem import job


def test_load_minimal_defaults(tmp_path):
    p = tmp_path / "job.yaml"
    p.write_text('run_cmd: "python train.py --seed {seed}"\n')
    spec = job.load(p)
    assert spec.accelerator == "none"
    assert spec.provider_pref == ["colab", "kaggle"]
    assert spec.effective_hours() == 12.0
    assert spec.needs_chain()
    assert spec.inputs == []


@pytest.mark.parametrize("field", ["est_hours", "vram_gb"])
@pytest.mark.parametrize("value", [".nan", ".inf", "-.inf"])
def test_non_finite_numbers_rejected(field, value):
    raw = {"accelerator": "none", "run_cmd": "python train.py --seed {seed}", field: value}
    with pytest.raises(job.JobError, match=field):
        job.validate(raw)


def test_load_full(tmp_path):
    p = tmp_path / "job.yaml"
    p.write_text(
        "accelerator: gpu-t4\nvram_gb: 12\nsize: light\nest_hours: 1.5\n"
        "deps: requirements.txt\nartifacts: [weights/, metrics.json]\n"
        "provider_pref: [kaggle, colab]\n"
        'run_cmd: "python train.py --seed {seed} --out {out}"\n'
    )
    spec = job.load(p)
    assert spec.accelerator == "gpu-t4"
    assert spec.effective_hours() == 1.5


def test_load_resolves_relative_deps_against_config_dir(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "requirements.txt").write_text("torch\n")
    config = project / "job.yaml"
    config.write_text('deps: requirements.txt\nrun_cmd: "python train.py --seed {seed}"\n')
    monkeypatch.chdir(tmp_path)
    spec = job.load(config)
    assert Path(spec.deps) == (project / "requirements.txt").resolve()


def test_load_keeps_absolute_deps(tmp_path):
    config = tmp_path / "job.yaml"
    config.write_text(f'deps: {tmp_path / "abs.txt"}\nrun_cmd: "python train.py --seed {{seed}}"\n')
    spec = job.load(config)
    assert spec.deps == str(tmp_path / "abs.txt")


def test_long_without_hours_needs_chain(tmp_path):
    p = tmp_path / "job.yaml"
    p.write_text('size: long\nrun_cmd: "python train.py --seed {seed}"\n')
    assert job.load(p).needs_chain()


@pytest.mark.parametrize(
    "body",
    [
        'accelerator: gpu-x\nrun_cmd: "python train.py --seed {seed}"\n',
        'accelerator: none\nvram_gb: 8\nrun_cmd: "python train.py --seed {seed}"\n',
        'bogus: 1\nrun_cmd: "python train.py --seed {seed}"\n',
        'run_cmd: "python train.py"\n',
        'size: huge\nrun_cmd: "python train.py --seed {seed}"\n',
        'provider_pref: [aws]\nrun_cmd: "python train.py --seed {seed}"\n',
    ],
)
def test_invalid_rejected(tmp_path, body):
    p = tmp_path / "job.yaml"
    p.write_text(body)
    with pytest.raises(job.JobError):
        job.load(p)


@pytest.mark.parametrize(
    "cmd",
    [
        "python train.py --seed {seed} {}",
        "python train.py --seed {seed} --lr {lr}",
        "python train.py --seed {seed} --bad {",
        "python train.py --seed {seed} --x {out.foo}",
        "python train.py --seed {seed} --x {seed[0]}",
    ],
)
def test_run_cmd_bad_placeholder_rejected(cmd):
    with pytest.raises(job.JobError, match="placeholder"):
        job.validate({"run_cmd": cmd})


def test_run_cmd_allows_doubled_braces():
    spec = job.validate({"run_cmd": "python train.py --seed {seed} --tag {{v1}}"})
    assert spec.run_cmd == "python train.py --seed {seed} --tag {{v1}}"


@pytest.mark.parametrize("name", ["metrics.json", "out/metrics.json", "weights/", "a/../b"])
def test_artifacts_inside_run_dir_accepted(name):
    spec = job.validate({"artifacts": [name], "run_cmd": "python train.py --seed {seed}"})
    assert spec.artifacts == [name]


@pytest.mark.parametrize("name", ["../../x", "/abs/path", "a/../../b", ".."])
def test_artifacts_escaping_run_dir_rejected(name):
    with pytest.raises(job.JobError, match=re.escape(name)):
        job.validate({"artifacts": [name], "run_cmd": "python train.py --seed {seed}"})


def test_skeleton_refuses_overwrite(tmp_path):
    p = tmp_path / "job.yaml"
    p.write_text("x: 1\n")
    with pytest.raises(job.JobError):
        job.write_skeleton(p)


def test_skeleton_loads_clean(tmp_path):
    p = job.write_skeleton(tmp_path / "job.yaml")
    spec = job.load(p)
    assert spec.accelerator == "none"
    assert spec.size == "light"
    text = p.read_text()
    for accelerator in job.ACCELERATORS:
        assert accelerator in text
    assert "inputs" in text


def test_inputs_parsed_and_normalized():
    spec = job.validate(
        {
            "inputs": ["model.py", "data/./loader.py"],
            "run_cmd": "python train.py --seed {seed}",
        }
    )
    assert spec.inputs == [
        job.Input(local="model.py", remote="model.py"),
        job.Input(local="data/./loader.py", remote="data/loader.py"),
    ]


@pytest.mark.parametrize(
    "name",
    ["", "/abs/x.py", "../x.py", "a/../../b.py", "..", "dir/", "a\\b.py", "."],
)
def test_invalid_input_paths_rejected(name):
    with pytest.raises(job.JobError, match="relative file path"):
        job.validate({"inputs": [name], "run_cmd": "python train.py --seed {seed}"})


def test_duplicate_inputs_after_normalization_rejected():
    with pytest.raises(job.JobError, match="duplicate input"):
        job.validate(
            {"inputs": ["model.py", "./model.py"], "run_cmd": "python train.py --seed {seed}"}
        )


@pytest.mark.parametrize("value", ["model.py", [1], ["ok.py", 2]])
def test_inputs_must_be_list_of_strings(value):
    with pytest.raises(job.JobError, match="inputs must be a list of strings"):
        job.validate({"inputs": value, "run_cmd": "python train.py --seed {seed}"})


def test_load_resolves_relative_inputs_against_config_dir(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "data").mkdir(parents=True)
    (project / "helper.py").write_text("x = 1\n")
    (project / "data" / "loader.py").write_text("y = 2\n")
    config = project / "job.yaml"
    config.write_text(
        'inputs:\n  - helper.py\n  - data/loader.py\nrun_cmd: "python train.py --seed {seed}"\n'
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    spec = job.load(config)
    assert [Path(i.local) for i in spec.inputs] == [
        (project / "helper.py").resolve(),
        (project / "data" / "loader.py").resolve(),
    ]
    assert [i.remote for i in spec.inputs] == ["helper.py", "data/loader.py"]


def test_load_keeps_absolute_input_locals(tmp_path, monkeypatch):
    helper = tmp_path / "abs_helper.py"
    helper.write_text("x = 1\n")
    config = tmp_path / "job.yaml"
    config.write_text('run_cmd: "python train.py --seed {seed}"\n')
    raw_spec = job.JobSpec(inputs=[job.Input(local=str(helper), remote="abs_helper.py")])
    monkeypatch.setattr(job, "validate", lambda raw: raw_spec)
    spec = job.load(config)
    assert spec.inputs == [job.Input(local=str(helper), remote="abs_helper.py")]


def test_draft_default_size_is_light(tmp_path):
    from trem import analyze

    script = tmp_path / "train.py"
    script.write_text("print('hi')\n")
    assert analyze.draft_job(script)["size"] == "light"
