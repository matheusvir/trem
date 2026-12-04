"""Command line for trem."""

from __future__ import annotations

import argparse
import sys

from trem import analyze as analyze_mod
from trem import job as job_mod
from trem import policy as policy_mod
from trem.adapters import colab as colab_mod
from trem.adapters.base import find_binary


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

    for name in ["run", "status", "fetch"]:
        p = sub.add_parser(name, help=f"{name} (not available yet).")
        p.add_argument("args", nargs="*")
        p.set_defaults(func=cmd_stub)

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


def cmd_stub(argv: argparse.Namespace) -> int:
    print(f"{argv.command}: not implemented yet", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
