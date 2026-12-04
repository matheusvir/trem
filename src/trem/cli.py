"""Command line for trem."""

from __future__ import annotations

import argparse
import sys

from trem import analyze as analyze_mod
from trem import job as job_mod
from trem import ledger as ledger_mod
from trem import manifest as manifest_mod
from trem import policy as policy_mod
from trem.adapters import base as base_mod
from trem.adapters import colab as colab_mod
from trem.adapters.base import AdapterError, find_binary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trem",
        description="Dispatch training scripts to Kaggle and Colab.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doctor = sub.add_parser("doctor", help="Check local runners and auth.")
    p_doctor.add_argument("--json", action="store_true")
    p_doctor.set_defaults(func=cmd_doctor)

    p_analyze = sub.add_parser("analyze", help="Classify a training script.")
    p_analyze.add_argument("script", help="Training script to classify.")
    p_analyze.add_argument("--draft", help="Write a draft job.yaml here.")
    p_analyze.set_defaults(func=cmd_analyze)

    p_plan = sub.add_parser("plan", help="Show where a job would run.")
    p_plan.add_argument("--config", required=True, help="Job spec file.")
    p_plan.add_argument("--no-colab", action="store_true")
    p_plan.add_argument("--no-kaggle", action="store_true")
    p_plan.set_defaults(func=cmd_plan)

    p_job = sub.add_parser("job", help="Manage job specs.")
    job_sub = p_job.add_subparsers(dest="job_command", required=True)
    p_init = job_sub.add_parser("init", help="Write a job.yaml skeleton.")
    p_init.add_argument("path", nargs="?", default="job.yaml")
    p_init.set_defaults(func=cmd_job_init)

    p_run = sub.add_parser("run", help="Execute a job on a provider.")
    p_run.add_argument("--config", required=True, help="Job spec file.")
    p_run.add_argument("--script", required=True, help="Training script to upload.")
    p_run.add_argument("--seed", required=True, type=int, help="Random seed.")
    p_run.add_argument("--yes", action="store_true", help="Confirm the plan.")
    p_run.add_argument("--provider", choices=["colab", "kaggle"])
    p_run.add_argument("--keep", action="store_true", help="Keep the VM after collecting.")
    p_run.add_argument("--runs-dir", default="runs")
    p_run.set_defaults(func=cmd_run)

    p_status = sub.add_parser("status", help="Show status of a run.")
    p_status.add_argument("run_id")
    p_status.add_argument("--runs-dir", default="runs")
    p_status.set_defaults(func=cmd_status)

    p_fetch = sub.add_parser("fetch", help="Download artifacts of a run.")
    p_fetch.add_argument("run_id")
    p_fetch.add_argument("--config", required=True, help="Job spec file.")
    p_fetch.add_argument("--out", help="Directory for artifacts.")
    p_fetch.add_argument("--runs-dir", default="runs")
    p_fetch.set_defaults(func=cmd_fetch)

    return parser


def cmd_doctor(argv: argparse.Namespace) -> int:
    state = {"kaggle": "adapter not available yet", "colab": colab_mod.probe()}
    if find_binary("kaggle") is None:
        state["kaggle"] = "binary not found: kaggle"
    if argv.json:
        import json

        print(json.dumps(state, indent=2, default=str))
    else:
        colab_state = state["colab"]
        if colab_state.get("available"):
            print(f"colab: ok ({colab_state.get('version', 'unknown version')})")
        else:
            print(f"colab: unavailable ({colab_state.get('reason')})")
        print(f"kaggle: {state['kaggle']}")
    return 0


def cmd_analyze(argv: argparse.Namespace) -> int:
    result = analyze_mod.analyze_script(argv.script)
    print(f"kind={result.kind} confidence={result.confidence}")
    for reason in result.reasons:
        print(f"- {reason}")
    if argv.draft:
        raw = analyze_mod.draft_job(argv.script)
        job_mod.dump(argv.draft, raw)
        print(f"draft written to {argv.draft} (confirm before use)")
    return 0


def cmd_plan(argv: argparse.Namespace) -> int:
    try:
        spec = job_mod.load(argv.config)
    except job_mod.JobError as exc:
        print(f"invalid job: {exc}", file=sys.stderr)
        return 2
    availability = policy_mod.default_availability()
    if argv.no_colab:
        availability["colab"] = {"available": False, "reason": "disabled by flag"}
    if argv.no_kaggle:
        availability["kaggle"] = {"available": False, "reason": "disabled by flag"}
    try:
        result = policy_mod.plan(spec, availability)
    except policy_mod.PolicyError as exc:
        print(f"no placement: {exc}", file=sys.stderr)
        return 1
    print(f"provider={result.provider} machine={result.machine}")
    print(result.reason)
    return 0


def cmd_job_init(argv: argparse.Namespace) -> int:
    try:
        job_mod.write_skeleton(argv.path)
    except job_mod.JobError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"skeleton written to {argv.path}")
    return 0


def cmd_run(argv: argparse.Namespace) -> int:
    import hashlib
    from pathlib import Path as _Path

    try:
        raw_bytes = _Path(argv.config).read_bytes()
    except OSError as exc:
        print(f"cannot read config: {exc}", file=sys.stderr)
        return 2
    try:
        spec = job_mod.load(argv.config)
    except job_mod.JobError as exc:
        print(f"invalid job: {exc}", file=sys.stderr)
        return 2
    if not argv.yes:
        print("refusing to run without --yes", file=sys.stderr)
        return 2
    if not _Path(argv.script).is_file():
        print(f"script not found: {argv.script}", file=sys.stderr)
        return 2
    availability = policy_mod.default_availability()
    if argv.provider:
        for name in availability:
            if name != argv.provider:
                availability[name] = {"available": False, "reason": "not selected"}
    try:
        placement = policy_mod.plan(spec, availability)
    except policy_mod.PolicyError as exc:
        print(f"no placement: {exc}", file=sys.stderr)
        return 1
    if placement.provider != "colab":
        print(f"{placement.provider} adapter not available yet", file=sys.stderr)
        return 2
    runs_dir = _Path(argv.runs_dir)
    spec_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
    run = ledger_mod.create(
        runs_dir,
        spec_hash=spec_hash,
        seed=argv.seed,
        provider=placement.provider,
        machine=placement.machine,
    )
    run_dir = runs_dir / run.id
    try:
        seq = colab_mod.build_run_steps(
            spec, placement.machine, script=argv.script, seed=argv.seed, session=run.id
        )
    except AdapterError as exc:
        ledger_mod.update(runs_dir, run.id, status="failed", finished_at=ledger_mod.now())
        print(str(exc), file=sys.stderr)
        return 1
    ledger_mod.update(
        runs_dir, run.id, remote_ref=run.id, remote_dir=seq.remote_dir, status="running"
    )
    try:
        for step in seq.steps:
            base_mod.run_step(step.argv, step.stdin)
        for step in colab_mod.build_collect_steps(run.id, seq.remote_dir, spec.artifacts, run_dir):
            base_mod.run_step(step.argv, step.stdin)
    except AdapterError as exc:
        print(str(exc), file=sys.stderr)
        if not argv.keep:
            _best_effort_stop(run.id)
        ledger_mod.update(runs_dir, run.id, status="failed", finished_at=ledger_mod.now())
        return 1
    manifest_mod.write(run_dir, run=ledger_mod.load(runs_dir, run.id), artifacts=spec.artifacts)
    if not argv.keep:
        try:
            base_mod.run_step(colab_mod.build_stop_step(run.id).argv)
        except AdapterError as exc:
            print(str(exc), file=sys.stderr)
            ledger_mod.update(runs_dir, run.id, status="failed", finished_at=ledger_mod.now())
            return 1
    ledger_mod.update(runs_dir, run.id, status="done", finished_at=ledger_mod.now())
    print(f"run {run.id} done in {run_dir}")
    return 0


def _best_effort_stop(session: str) -> None:
    try:
        base_mod.run_step(colab_mod.build_stop_step(session).argv)
    except AdapterError:
        pass


def cmd_status(argv: argparse.Namespace) -> int:
    try:
        run = ledger_mod.load(argv.runs_dir, argv.run_id)
    except (OSError, TypeError, KeyError) as exc:
        print(f"unknown run: {argv.run_id} ({exc})", file=sys.stderr)
        return 1
    print(f"run={run.id} status={run.status} provider={run.provider} machine={run.machine}")
    if run.remote_ref:
        print(f"session={run.remote_ref}")
    return 0


def cmd_fetch(argv: argparse.Namespace) -> int:
    from pathlib import Path as _Path

    try:
        run = ledger_mod.load(argv.runs_dir, argv.run_id)
    except (OSError, TypeError, KeyError) as exc:
        print(f"unknown run: {argv.run_id} ({exc})", file=sys.stderr)
        return 1
    try:
        spec = job_mod.load(argv.config)
    except job_mod.JobError as exc:
        print(f"invalid job: {exc}", file=sys.stderr)
        return 2
    if run.provider != "colab":
        print(f"{run.provider} adapter not available yet", file=sys.stderr)
        return 2
    if not run.remote_dir:
        print("run has no remote dir recorded", file=sys.stderr)
        return 1
    out = _Path(argv.out) if argv.out else _Path(argv.runs_dir) / run.id
    try:
        for step in colab_mod.build_collect_steps(
            run.remote_ref or run.id, run.remote_dir, spec.artifacts, out
        ):
            base_mod.run_step(step.argv, step.stdin)
    except AdapterError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    manifest_mod.write(out, run=run, artifacts=spec.artifacts)
    print(f"artifacts in {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
