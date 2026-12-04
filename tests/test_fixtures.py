"""Golden classification for representative training scripts."""

from pathlib import Path

from trem import analyze, job

FIXTURES = Path(__file__).parent / "fixtures" / "scripts"

EXPECTED = {
    "torch_cuda.py": ("gpu", "high"),
    "sklearn_cpu.py": ("cpu", "high"),
    "transformers_gpu.py": ("gpu", "high"),
    "no_deps.py": ("cpu", "low"),
    "mixed_ambiguous.py": ("ambiguous", "low"),
    # Manifest wins: torch import, but the job declares CPU.
    "manifest_override.py": ("gpu", "high"),
}


def test_fixtures_classify_as_expected():
    for name, (kind, confidence) in EXPECTED.items():
        result = analyze.analyze_script(FIXTURES / name)
        assert (result.kind, result.confidence) == (kind, confidence), name


def test_manifest_wins_over_scan():
    raw = analyze.draft_job(FIXTURES / "manifest_override.py")
    raw["accelerator"] = "none"  # human correction: trains on CPU
    spec = job.validate(raw)
    assert spec.accelerator == "none"
