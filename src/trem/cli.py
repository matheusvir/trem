"""Command line for trem (phase 0: scaffolding)."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trem",
        description="Dispatch training scripts to Kaggle and Colab.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doctor = sub.add_parser("doctor", help="Check local runners and auth.")
    p_doctor.add_argument("--json", action="store_true", help="Machine readable output.")
    p_doctor.set_defaults(func=cmd_doctor)

    for name, help_text in [
        ("analyze", "Classify a training script."),
        ("plan", "Show where a job would run."),
        ("run", "Execute a job on a provider."),
        ("status", "Show status of a run."),
        ("fetch", "Download artifacts of a run."),
        ("job", "Manage job specs."),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("args", nargs="*", help="Reserved for later phases.")
        p.set_defaults(func=cmd_stub)

    return parser


def cmd_doctor(argv: argparse.Namespace) -> int:
    if argv.json:
        print('{"kaggle": "unknown", "colab": "unknown"}')
    else:
        print("no providers configured")
    return 0


def cmd_stub(argv: argparse.Namespace) -> int:
    print(f"{argv.command}: not implemented in phase 0", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
