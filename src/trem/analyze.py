"""Classify a training script as CPU or GPU bound (heuristic, manifest wins)."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

GPU_MODULES = {"torch", "jax", "tensorflow", "transformers", "diffusers", "triton"}
GPU_TOKENS = {".cuda(", '.to("cuda"', ".to('cuda'", "cuda:"}
CPU_MODULES = {"sklearn", "lightgbm", "xgboost", "treys", "pyeval7", "eval7"}


@dataclass(frozen=True)
class Analysis:
    kind: str  # cpu | gpu | ambiguous
    confidence: str  # high | low
    reasons: list[str] = field(default_factory=list)
    gpu_markers: list[str] = field(default_factory=list)
    cpu_markers: list[str] = field(default_factory=list)


def analyze_script(path: str | Path) -> Analysis:
    text = Path(path).read_text()
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return Analysis(kind="ambiguous", confidence="low", reasons=[f"unparseable: {exc}"])
    imported = _top_level_imports(tree)
    gpu = sorted(imported & GPU_MODULES)
    cpu = sorted(imported & CPU_MODULES)
    lowered = text.lower()
    if any(tok in lowered for tok in ("cuda", "gpu")):
        gpu = sorted(set(gpu) | {"cuda-token"})
    if not gpu and not cpu:
        return Analysis(kind="cpu", confidence="low", reasons=["no framework markers"])
    if gpu and not cpu:
        return Analysis(
            kind="gpu",
            confidence="high",
            reasons=[f"gpu markers: {', '.join(gpu)}"],
            gpu_markers=gpu,
        )
    if cpu and not gpu:
        return Analysis(
            kind="cpu",
            confidence="high",
            reasons=[f"cpu markers: {', '.join(cpu)}"],
            cpu_markers=cpu,
        )
    return Analysis(
        kind="ambiguous",
        confidence="low",
        reasons=[f"mixed markers (gpu: {gpu}, cpu: {cpu}); needs job.yaml"],
        gpu_markers=gpu,
        cpu_markers=cpu,
    )


def draft_job(script: str | Path) -> dict:
    """Draft a job.yaml mapping from a script; a human confirms it."""
    analysis = analyze_script(script)
    accelerator = "gpu-any" if analysis.kind == "gpu" else "none"
    return {
        "accelerator": accelerator,
        "vram_gb": 0,
        "size": "medium",
        "deps": None,
        "artifacts": [],
        "provider_pref": ["colab", "kaggle"],
        "run_cmd": f"python {Path(script).name} --seed {{seed}}",
    }


def _top_level_imports(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names
