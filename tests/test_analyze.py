from trem import analyze, job


def write(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(body)
    return p


def test_torch_cuda_is_gpu(tmp_path):
    p = write(tmp_path, "t.py", "import torch\nmodel.to('cuda')\n")
    result = analyze.analyze_script(p)
    assert result.kind == "gpu"
    assert result.confidence == "high"


def test_sklearn_is_cpu(tmp_path):
    p = write(tmp_path, "t.py", "from sklearn.ensemble import RF\n")
    result = analyze.analyze_script(p)
    assert (result.kind, result.confidence) == ("cpu", "high")


def test_mixed_is_ambiguous(tmp_path):
    p = write(tmp_path, "t.py", "import torch\nimport sklearn\n")
    result = analyze.analyze_script(p)
    assert result.kind == "ambiguous"


def test_no_markers_defaults_cpu_low(tmp_path):
    p = write(tmp_path, "t.py", "print('hello')\n")
    result = analyze.analyze_script(p)
    assert (result.kind, result.confidence) == ("cpu", "low")


def test_unparseable_is_ambiguous(tmp_path):
    p = write(tmp_path, "t.py", "def broken(:\n")
    result = analyze.analyze_script(p)
    assert result.kind == "ambiguous"


def test_draft_validates(tmp_path):
    p = write(tmp_path, "train_dqn.py", "import torch\n")
    spec = job.validate(analyze.draft_job(p))
    assert spec.accelerator == "gpu-any"


def test_comment_gpu_mention_is_cpu_low(tmp_path):
    p = write(tmp_path, "t.py", "# TODO: try on gpu later\nprint('hello')\n")
    result = analyze.analyze_script(p)
    assert (result.kind, result.confidence) == ("cpu", "low")
    assert result.gpu_markers == []


def test_cuda_in_string_literal_is_cpu_low(tmp_path):
    p = write(tmp_path, "t.py", "label = 'this runs on cuda one day'\nprint(label)\n")
    result = analyze.analyze_script(p)
    assert (result.kind, result.confidence) == ("cpu", "low")


def test_draft_comment_gpu_mention_stays_cpu(tmp_path):
    p = write(tmp_path, "t.py", "# TODO: try on gpu later\nprint('hello')\n")
    assert analyze.draft_job(p)["accelerator"] == "none"
