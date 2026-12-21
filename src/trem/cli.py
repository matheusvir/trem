"""Command line for trem."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from trem import analyze as analyze_mod
from trem import job as job_mod
from trem import ledger as ledger_mod
from trem import manifest as manifest_mod
from trem import policy as policy_mod
from trem import skill as skill_mod
from trem.adapters import base as base_mod
from trem.adapters import colab as colab_mod
from trem.adapters import kaggle as kaggle_mod
from trem.adapters.base import AdapterError


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {text!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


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
    p_plan.add_argument(
        "--offline",
        action="store_true",
        help="Skip provider probes and plan against the static machine table.",
    )
    p_plan.set_defaults(func=cmd_plan)

    p_job = sub.add_parser("job", help="Manage job specs.")
    job_sub = p_job.add_subparsers(dest="job_command", required=True)
    p_init = job_sub.add_parser("init", help="Write a job.yaml skeleton.")
    p_init.add_argument("path", nargs="?", default="job.yaml")
    p_init.set_defaults(func=cmd_job_init)

    p_skill = sub.add_parser("skill", help="Manage the agent skill.")
    skill_sub = p_skill.add_subparsers(dest="skill_command", required=True)
    p_install = skill_sub.add_parser("install", help="Install the skill into user scope.")
    p_install.add_argument("--from", dest="source", default=None)
    p_install.add_argument("--dest", default=None)
    p_install.set_defaults(func=cmd_skill_install)

    p_run = sub.add_parser("run", help="Execute a job on a provider.")
    p_run.add_argument("--config", required=True, help="Job spec file.")
    p_run.add_argument("--script", required=True, help="Training script to upload.")
    p_run.add_argument("--seed", required=True, type=int, help="Random seed.")
    p_run.add_argument("--yes", action="store_true", help="Confirm the plan.")
    p_run.add_argument("--provider", choices=["colab", "kaggle"])
    p_run.add_argument("--keep", action="store_true", help="Keep the VM after collecting.")
    p_run.add_argument(
        "--wait-timeout",
        type=_positive_int,
        default=43200,
        help="Sleep budget in seconds before giving up waiting (default 43200).",
    )
    p_run.add_argument("--runs-dir", default="runs")
    p_run.set_defaults(func=cmd_run)

    p_status = sub.add_parser("status", help="Show status of a run.")
    p_status.add_argument("run_id")
    p_status.add_argument("--runs-dir", default="runs")
    p_status.set_defaults(func=cmd_status)

    p_stop = sub.add_parser("stop", help="Stop a Colab session left running.")
    p_stop.add_argument("run_id")
    p_stop.add_argument("--runs-dir", default="runs")
    p_stop.set_defaults(func=cmd_stop)

    p_quota = sub.add_parser("quota", help="Show provider quotas.")
    p_quota.add_argument("--json", action="store_true")
    p_quota.set_defaults(func=cmd_quota)

    p_fetch = sub.add_parser("fetch", help="Download artifacts of a run.")
    p_fetch.add_argument("run_id")
    p_fetch.add_argument("--config", required=True, help="Job spec file.")
    p_fetch.add_argument("--out", help="Directory for artifacts.")
    p_fetch.add_argument("--runs-dir", default="runs")
    p_fetch.set_defaults(func=cmd_fetch)

    return parser


def cmd_doctor(argv: argparse.Namespace) -> int:
    state = {"colab": colab_mod.probe(), "kaggle": kaggle_mod.probe()}
    if argv.json:
        import json

        print(json.dumps(state, indent=2, default=str))
    else:
        colab_state = state["colab"]
        if colab_state.get("available"):
            print(f"colab: ok ({colab_state.get('version', 'unknown version')})")
        else:
            print(f"colab: unavailable ({colab_state.get('reason')})")
        kaggle_state = state["kaggle"]
        if kaggle_state.get("available"):
            who = kaggle_state.get("username")
            print(f"kaggle: ok ({who})" if who else "kaggle: ok")
        else:
            print(f"kaggle: unavailable ({kaggle_state.get('reason')})")
    return 0


def cmd_analyze(argv: argparse.Namespace) -> int:
    try:
        result = analyze_mod.analyze_script(argv.script)
    except FileNotFoundError:
        print(f"script not found: {argv.script}", file=sys.stderr)
        return 2
    except (OSError, UnicodeDecodeError) as exc:
        print(f"cannot read script: {exc}", file=sys.stderr)
        return 2
    print(f"kind={result.kind} confidence={result.confidence}")
    for reason in result.reasons:
        print(f"- {reason}")
    if argv.draft:
        raw = analyze_mod.draft_job(argv.script)
        try:
            job_mod.dump(argv.draft, raw)
        except (job_mod.JobError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"draft written to {argv.draft} (confirm before use)")
    return 0


def _kaggle_quota_note(quota: dict) -> str | None:
    """Warn-only: a zero GPU quota does not remove the provider from placement."""
    gpu = quota.get("resources", {}).get("GPU")
    if not gpu:
        return None
    match = re.match(r"\s*([0-9.]+)", str(gpu.get("remaining", "")))
    if match:
        try:
            if float(match.group(1)) <= 0:
                return "kaggle GPU quota exhausted"
        except ValueError:
            return None
    return None


def _colab_quota_note(quota: dict) -> str | None:
    """Warn-only: an exhausted compute-unit balance does not remove the provider."""
    if not quota.get("available"):
        return None
    balance = quota.get("balance_cu")
    if balance is None:
        return None
    try:
        if float(balance) <= 0:
            return "colab compute-unit balance exhausted"
    except (TypeError, ValueError):
        return None
    return None


def _build_availability(
    offline: bool = False,
    strict: bool = False,
    only: str | None = None,
    exclude: tuple[str, ...] = (),
    probe_versions: dict | None = None,
) -> tuple[dict, list[str]]:
    """Probe the selected providers once and build a policy availability dict.

    `strict` (cmd_run) fails closed when a CLI is missing; the permissive mode
    (cmd_plan) falls back to the static table with a warning. Providers outside
    `only`/`exclude` are not probed and are not marked available.
    """
    warnings: list[str] = []
    if only:
        targets = [only]
    else:
        targets = list(policy_mod.DEFAULT_GPUS)
    targets = [provider for provider in targets if provider not in exclude]
    if offline:
        warnings.append("availability not checked (--offline); using static table")
        return (
            {
                provider: {
                    "available": True,
                    "gpus": list(policy_mod.DEFAULT_GPUS[provider]),
                }
                for provider in targets
            },
            warnings,
        )
    availability: dict = {}
    for provider in targets:
        if provider == "kaggle":
            state = kaggle_mod.quota()
            if not state.get("available"):
                probe_state = kaggle_mod.probe()
                if probe_state.get("available"):
                    warnings.append(
                        "kaggle: quota table unreadable, assuming availability from probe"
                    )
                    state = {"available": True}
                elif probe_state.get("reason"):
                    merged = dict(state)
                    merged["reason"] = probe_state["reason"]
                    if probe_state.get("missing_binary"):
                        merged["missing_binary"] = True
                    state = merged
        else:
            state = colab_mod.probe()
            if probe_versions is not None and state.get("version"):
                probe_versions["colab"] = state["version"]
        gpus = list(policy_mod.DEFAULT_GPUS[provider])
        if state.get("missing_binary"):
            if strict:
                availability[provider] = {
                    "available": False,
                    "reason": state.get("reason", "binary not found"),
                    "gpus": gpus,
                }
            else:
                availability[provider] = {"available": True, "gpus": gpus}
                warnings.append(
                    f"{provider}: CLI not installed, assuming availability from static table"
                )
            continue
        if state.get("available"):
            availability[provider] = {"available": True, "gpus": gpus}
            if provider == "kaggle":
                note = _kaggle_quota_note(state)
                if note:
                    warnings.append(note)
            elif provider == "colab":
                note = _colab_quota_note(colab_mod.quota())
                if note:
                    warnings.append(note)
            continue
        availability[provider] = {
            "available": False,
            "reason": state.get("reason") or "unavailable",
            "gpus": gpus,
        }
    return availability, warnings


def cmd_plan(argv: argparse.Namespace) -> int:
    try:
        spec = job_mod.load(argv.config)
    except job_mod.JobError as exc:
        print(f"invalid job: {exc}", file=sys.stderr)
        return 2
    if spec.needs_chain():
        print(f"no placement: {policy_mod.CHAIN_MESSAGE}", file=sys.stderr)
        return 1
    exclude = tuple(
        name for name, blocked in (("colab", argv.no_colab), ("kaggle", argv.no_kaggle)) if blocked
    )
    availability, warnings = _build_availability(getattr(argv, "offline", False), exclude=exclude)
    for warning in warnings:
        print(warning, file=sys.stderr)
    if argv.no_colab:
        availability["colab"] = {
            "available": False,
            "reason": "disabled by flag",
            "gpus": list(policy_mod.DEFAULT_GPUS["colab"]),
        }
    if argv.no_kaggle:
        availability["kaggle"] = {
            "available": False,
            "reason": "disabled by flag",
            "gpus": list(policy_mod.DEFAULT_GPUS["kaggle"]),
        }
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
    except (job_mod.JobError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"skeleton written to {argv.path}")
    return 0


def cmd_skill_install(argv: argparse.Namespace) -> int:
    try:
        installed = skill_mod.install(argv.source, argv.dest)
    except skill_mod.SkillError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"cannot install skill: {exc}", file=sys.stderr)
        return 2
    print(f"skill installed to {installed}")
    return 0


def cmd_run(argv: argparse.Namespace) -> int:
    import hashlib

    try:
        raw_bytes = Path(argv.config).read_bytes()
    except OSError as exc:
        print(f"cannot read config: {exc}", file=sys.stderr)
        return 2
    try:
        spec = job_mod.load(argv.config)
    except job_mod.JobError as exc:
        print(f"invalid job: {exc}", file=sys.stderr)
        return 2
    if spec.needs_chain():
        print(f"no placement: {policy_mod.CHAIN_MESSAGE}", file=sys.stderr)
        return 1
    if not argv.yes:
        print("refusing to run without --yes", file=sys.stderr)
        return 2
    if not Path(argv.script).is_file():
        print(f"script not found: {argv.script}", file=sys.stderr)
        return 2
    probe_versions: dict = {}
    availability, warnings = _build_availability(
        False, strict=True, only=argv.provider, probe_versions=probe_versions
    )
    for warning in warnings:
        print(warning, file=sys.stderr)
    try:
        placement = policy_mod.plan(spec, availability)
    except policy_mod.PolicyError as exc:
        print(f"no placement: {exc}", file=sys.stderr)
        return 1
    runs_dir = Path(argv.runs_dir)
    spec_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
    # Capture git/tool state before dispatch so a commit or edit during the run
    # cannot be misrecorded, and the manifest is stable across fetches.
    env = manifest_mod.capture_env(
        Path(argv.script).resolve().parent,
        colab_version=probe_versions.get("colab"),
    )
    try:
        run = ledger_mod.create(
            runs_dir,
            spec_hash=spec_hash,
            seed=argv.seed,
            provider=placement.provider,
            machine=placement.machine,
            git_sha=env["git_sha"],
            git_dirty=env["git_dirty"],
            tool_versions=env["tool_versions"],
        )
    except (OSError, RuntimeError) as exc:
        print(f"cannot create run: {exc}", file=sys.stderr)
        return 2
    if placement.provider == "kaggle":
        return _run_kaggle(argv, spec, placement, run)
    return _run_colab(argv, spec, placement, run)


def _safe_update(runs_dir, run_id, **fields) -> None:
    """Record ledger state; a corrupt/unwritable ledger must not kill a run."""
    try:
        ledger_mod.update(runs_dir, run_id, **fields)
    except (ledger_mod.CorruptRun, OSError) as exc:
        print(f"warning: cannot record run outcome: {exc}", file=sys.stderr)


def _load_run_or(runs_dir, run_id, fallback):
    """Fresh ledger load for the manifest, falling back to the in-memory run."""
    try:
        return ledger_mod.load(runs_dir, run_id)
    except (ledger_mod.CorruptRun, OSError, ValueError):
        return fallback


def _run_colab(argv, spec, placement, run) -> int:
    runs_dir = Path(argv.runs_dir)
    run_dir = runs_dir / run.id
    try:
        seq = colab_mod.build_run_steps(
            spec, placement.machine, script=argv.script, seed=argv.seed, session=run.id
        )
    except AdapterError as exc:
        _safe_update(runs_dir, run.id, status="failed", finished_at=ledger_mod.now())
        print(str(exc), file=sys.stderr)
        return 1
    run.remote_ref = run.id
    _safe_update(runs_dir, run.id, remote_ref=run.id, remote_dir=seq.remote_dir, status="running")
    try:
        _execute(seq.steps)
        collect = colab_mod.build_collect_steps(run.id, seq.remote_dir, spec.artifacts, run_dir)
        try:
            _ensure_local_dirs(run_dir, spec.artifacts)
        except OSError as exc:
            print(f"cannot create local artifact directory {run_dir}: {exc}", file=sys.stderr)
            print(f"resume with 'trem fetch {run.id} --config {argv.config}'", file=sys.stderr)
            stopped = False
            if not argv.keep:
                stopped = _best_effort_stop(run.id)
            if not stopped:
                print(
                    f"session {run.id} may still be running; stop it with 'trem stop {run.id}'",
                    file=sys.stderr,
                )
            return 2
        landed = _collect(collect, spec.artifacts)
    except KeyboardInterrupt:
        return _interrupt_exit(run.id, keep=argv.keep)
    except AdapterError as exc:
        print(str(exc), file=sys.stderr)
        if not argv.keep:
            _best_effort_stop(run.id)
        _safe_update(runs_dir, run.id, status="failed", finished_at=ledger_mod.now())
        return 1
    if spec.artifacts and not landed:
        print(
            f"warning: no artifacts landed for run {run.id}; retry the download with "
            f"'trem fetch {run.id} --config {argv.config}'.",
            file=sys.stderr,
        )
    # Manifest write and final stop are still interruptible: a Ctrl-C here must
    # not leave the VM running behind a traceback, and must not touch the ledger.
    try:
        try:
            manifest_mod.write(run_dir, run=_load_run_or(runs_dir, run.id, run), artifacts=landed)
        except (OSError, ValueError, TypeError) as exc:
            print(f"warning: manifest not written: {exc}", file=sys.stderr)
        if not argv.keep:
            try:
                base_mod.run_step(colab_mod.build_stop_step(run.id).argv)
            except AdapterError as exc:
                print(str(exc), file=sys.stderr)
                _safe_update(runs_dir, run.id, status="failed", finished_at=ledger_mod.now())
                return 1
        _safe_update(runs_dir, run.id, status="done", finished_at=ledger_mod.now())
    except KeyboardInterrupt:
        return _interrupt_exit(run.id, keep=argv.keep)
    print(f"run {run.id} done in {run_dir}")
    return 0


def _run_kaggle(argv, spec, placement, run) -> int:
    runs_dir = Path(argv.runs_dir)
    run_dir = runs_dir / run.id
    kernel_dir = run_dir / "kernel"
    try:
        bundle = kaggle_mod.build_kernel_dir(
            spec,
            placement.machine,
            script=argv.script,
            seed=argv.seed,
            session=run.id,
            kernel_dir=kernel_dir,
            username=None,
        )
    except AdapterError as exc:
        _safe_update(runs_dir, run.id, status="failed", finished_at=ledger_mod.now())
        print(str(exc), file=sys.stderr)
        return 1
    except OSError as exc:
        _safe_update(runs_dir, run.id, status="failed", finished_at=ledger_mod.now())
        print(f"cannot write kernel bundle: {exc}", file=sys.stderr)
        return 2
    run.remote_ref = bundle["ref"]
    _safe_update(runs_dir, run.id, remote_ref=bundle["ref"], status="running")
    try:
        kaggle_mod.push(kernel_dir)
        final = kaggle_mod.wait(bundle["ref"], timeout_s=argv.wait_timeout)
        try:
            _ensure_local_dirs(run_dir, spec.artifacts)
        except OSError as exc:
            print(f"cannot create local artifact directory {run_dir}: {exc}", file=sys.stderr)
            print(f"resume with 'trem fetch {run.id} --config {argv.config}'", file=sys.stderr)
            return 2
        kaggle_mod.fetch(bundle["ref"], run_dir)
    except kaggle_mod.WaitTimeout as exc:
        tail = exc.last_output.strip()[-200:]
        detail = f" last status: {tail}" if tail else ""
        print(
            f"wait timed out; run {run.id} stays running. Resume with "
            f"'trem status {run.id}' and 'trem fetch {run.id} --config {argv.config}'."
            f"{detail}",
            file=sys.stderr,
        )
        return 124
    except AdapterError as exc:
        print(str(exc), file=sys.stderr)
        _safe_update(runs_dir, run.id, status="failed", finished_at=ledger_mod.now())
        return 1
    except KeyboardInterrupt:
        print("interrupted; run stays marked running, fetch it later", file=sys.stderr)
        return 130
    try:
        manifest_mod.write(
            run_dir, run=_load_run_or(runs_dir, run.id, run), artifacts=spec.artifacts
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"warning: manifest not written: {exc}", file=sys.stderr)
    if not kaggle_mod.succeeded(final):
        print(f"kernel failed remotely: {final.strip()[-200:]}", file=sys.stderr)
        _safe_update(runs_dir, run.id, status="failed", finished_at=ledger_mod.now())
        return 1
    _safe_update(runs_dir, run.id, status="done", finished_at=ledger_mod.now())
    print(f"run {run.id} done in {run_dir} ({final.strip()[-80:]})")
    return 0


def _execute(steps) -> None:
    """Run provider steps with visible progress. Only idempotent steps retry."""
    total = len(steps)
    for i, step in enumerate(steps, 1):
        print(f"[{i}/{total}] {step.desc or ' '.join(step.argv)}", flush=True)
        if step.idempotent:
            base_mod.run_with_retry(step.argv, step.stdin)
        else:
            base_mod.run_step(step.argv, step.stdin)


def _collect(steps, artifacts) -> list[str]:
    """Run collect steps, tolerating partial failures. Returns landed artifacts.

    A failing artifact download only skips that artifact; a failing log export
    is warned about and skipped. Exec steps do not go through here, so a run
    still fails hard when the script itself fails.
    """
    landed: list[str] = []
    total = len(steps)
    for i, step in enumerate(steps, 1):
        print(f"[{i}/{total}] {step.desc or ' '.join(step.argv)}", flush=True)
        try:
            if step.idempotent:
                base_mod.run_with_retry(step.argv, step.stdin)
            else:
                base_mod.run_step(step.argv, step.stdin)
        except AdapterError as exc:
            if step.artifact is not None:
                print(f"warning: missing artifact {step.artifact}: {exc}", file=sys.stderr)
            else:
                print(f"warning: {step.desc or 'collect step'} failed: {exc}", file=sys.stderr)
            continue
        if step.artifact is not None:
            landed.append(step.artifact)
    return [name for name in artifacts if name in landed]


def _ensure_local_dirs(base_dir, artifacts) -> None:
    """Create the run dir and every artifact parent before downloading."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    for name in artifacts:
        (base / name).parent.mkdir(parents=True, exist_ok=True)


def _best_effort_stop(session: str) -> bool:
    """Try to stop a session. True when stopped, False when it may still run."""
    try:
        base_mod.run_step(colab_mod.build_stop_step(session).argv)
    except AdapterError:
        return False
    except KeyboardInterrupt:
        print(
            f"stop interrupted; recover with 'colab stop -s {session}'.",
            file=sys.stderr,
        )
        return False
    return True


def _interrupt_exit(run_id: str, *, keep: bool) -> int:
    """Report a Ctrl-C recovery path and return the interrupt exit code."""
    stopped = False if keep else _best_effort_stop(run_id)
    if stopped:
        print(
            f"interrupted; session {run_id} was stopped, artifacts were not "
            f"collected. Confirm with 'colab stop -s {run_id}' or recover with "
            f"'trem stop {run_id}'.",
            file=sys.stderr,
        )
    else:
        print(
            f"interrupted; session {run_id} left running. Stop it with "
            f"'colab stop -s {run_id}' or 'trem stop {run_id}'.",
            file=sys.stderr,
        )
    return 130


def cmd_quota(argv: argparse.Namespace) -> int:
    colab = colab_mod.quota()
    kaggle = kaggle_mod.quota()
    if argv.json:
        import json

        print(json.dumps({"colab": colab, "kaggle": kaggle}, indent=2))
        return 0
    if colab.get("available"):
        print(f"colab: balance {colab['balance_cu']} CU, rate {colab['rate_cu_per_h']}/h")
    else:
        print(f"colab: unavailable ({colab.get('reason')})")
    if kaggle.get("available"):
        for name, res in kaggle["resources"].items():
            print(f"kaggle {name}: {res['remaining']} remaining of {res['total']}")
    else:
        print(f"kaggle: unavailable ({kaggle.get('reason')})")
    return 0


def cmd_status(argv: argparse.Namespace) -> int:
    try:
        run = ledger_mod.load(argv.runs_dir, argv.run_id)
    except (OSError, TypeError, KeyError, ValueError) as exc:
        print(f"unknown run: {argv.run_id} ({exc})", file=sys.stderr)
        return 1
    print(f"run={run.id} status={run.status} provider={run.provider} machine={run.machine}")
    if run.remote_ref:
        print(f"session={run.remote_ref}")
    return 0


def cmd_fetch(argv: argparse.Namespace) -> int:
    try:
        run = ledger_mod.load(argv.runs_dir, argv.run_id)
    except (OSError, TypeError, KeyError, ValueError) as exc:
        print(f"unknown run: {argv.run_id} ({exc})", file=sys.stderr)
        return 1
    try:
        spec = job_mod.load(argv.config)
    except job_mod.JobError as exc:
        print(f"invalid job: {exc}", file=sys.stderr)
        return 2
    if run.provider == "kaggle":
        if not run.remote_ref:
            print("run has no kernel ref recorded", file=sys.stderr)
            return 1
        out = Path(argv.out) if argv.out else Path(argv.runs_dir) / run.id
        try:
            _ensure_local_dirs(out, spec.artifacts)
        except OSError as exc:
            print(f"cannot write artifacts to {out}: {exc}", file=sys.stderr)
            return 2
        try:
            kaggle_mod.fetch(run.remote_ref, out)
        except AdapterError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        try:
            manifest_mod.write(out, run=run, artifacts=spec.artifacts)
        except OSError as exc:
            print(f"artifacts in {out}; manifest not written: {exc}", file=sys.stderr)
            return 2
        try:
            final = kaggle_mod.live_status(run.remote_ref)
        except AdapterError as exc:
            print(
                f"warning: cannot read kernel status for {run.remote_ref}: {exc}",
                file=sys.stderr,
            )
            return 1
        if not kaggle_mod.finished(final):
            if kaggle_mod.status_token(final) is None:
                print(
                    f"cannot parse kernel status for {run.remote_ref}: {final.strip()[-200:]}",
                    file=sys.stderr,
                )
                return 1
            print(
                f"kernel {run.remote_ref} is still running; artifacts may be incomplete",
                file=sys.stderr,
            )
            return 1
        if not kaggle_mod.succeeded(final):
            print(f"kernel failed remotely: {final.strip()[-200:]}", file=sys.stderr)
            return 1
        print(f"artifacts in {out}")
        return 0
    if not run.remote_dir:
        print("run has no remote dir recorded", file=sys.stderr)
        return 1
    out = Path(argv.out) if argv.out else Path(argv.runs_dir) / run.id
    collect = colab_mod.build_collect_steps(
        run.remote_ref or run.id, run.remote_dir, spec.artifacts, out
    )
    try:
        _ensure_local_dirs(out, spec.artifacts)
    except OSError as exc:
        print(f"cannot write artifacts to {out}: {exc}", file=sys.stderr)
        return 2
    landed = _collect(collect, spec.artifacts)
    try:
        manifest_mod.write(out, run=run, artifacts=landed)
    except OSError as exc:
        print(f"artifacts in {out}; manifest not written: {exc}", file=sys.stderr)
        return 2
    if spec.artifacts and not landed:
        return 1
    print(f"artifacts in {out}")
    return 0


def cmd_stop(argv: argparse.Namespace) -> int:
    try:
        run = ledger_mod.load(argv.runs_dir, argv.run_id)
    except (OSError, TypeError, KeyError, ValueError) as exc:
        print(f"unknown run: {argv.run_id} ({exc})", file=sys.stderr)
        return 1
    if run.provider == "kaggle":
        print(
            "kaggle: a pushed kernel cannot be recalled; nothing to stop.",
            file=sys.stderr,
        )
        return 0
    session = run.remote_ref or run.id
    try:
        base_mod.run_step(colab_mod.build_stop_step(session).argv)
    except AdapterError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"session {session} stopped")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
