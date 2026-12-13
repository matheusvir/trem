# Contributing to trem

`trem` dispatches Python training scripts to Kaggle and Colab hardware
from a versioned CLI. This document is the workflow reference for anyone
contributing: language, issues, branches, commits, pull requests,
verification, and the security invariants you must not break.

## Language

English is the repository language. Write in English:

- commit messages and branch names
- issues, pull requests, and code review comments
- user-facing strings in code (CLI output, error messages)
- new documentation and new file names

Rationale: mixed-language git history is unsearchable, and the tool is
meant for strangers, not just the original team.

## Setup

Requires Python >= 3.11, git, and [uv](https://astral.sh/uv/).

```sh
git clone https://github.com/matheusvir/trem.git
cd trem
uv sync
```

Commands you will use constantly:

| Command | What it does |
|---|---|
| `uv run trem --help` | run the CLI from the working tree |
| `uv run --group dev pytest` | full test suite (must stay green) |
| `uvx ruff check src tests` | lint |
| `uvx ruff format --check src tests` | format check |

Run tests from the repository root. Tests never touch real APIs:
external CLIs are faked with `monkeypatch` (see `tests/test_colab.py`),
and any new network-touching code must follow that pattern instead of
calling the real provider.

## Issues are the unit of work

Every change starts with an issue. If the work is not worth an issue, it
is not worth a branch.

- One issue, one deliverable. If the scope grows, open a new issue instead
  of widening the current one.
- Label new issues: one of `type:task` / `type:bug`, one `priority:*`, one
  `effort:*`.
- Title format: `area: short description` (e.g. `run: support retries on
  setup steps`).
- Body format: Effort, Priority, Context, Objective, Acceptance criteria,
  Depends on / Refs (see issue #1 for the template).
- The acceptance criteria in the issue are the definition of done.

## Branches

`main` is where releases come from. All work lands through a pull request.

Branch off an up-to-date `main`, named after the issue:

```text
task/<issue-number>-<short-slug>
```

Rules:

- One branch implements exactly one issue.
- Keep the branch focused: unrelated fixes go to their own issue and branch.
- Delete the branch after merge.

## Commits

Conventional Commits, with the issue number as the scope:

```text
<type>(#<issue>): <imperative description>
```

| Type | Use for |
|---|---|
| `feat(#N)` | New behavior or capability |
| `fix(#N)` | Bug fix |
| `test(#N)` | Adding or fixing tests |
| `docs(#N)` | Documentation |
| `ci(#N)` | Build pipeline and workflows |
| `refactor(#N)` / `chore(#N)` | No-behavior changes |

Rules:

- Subject in imperative mood, lowercase, no trailing period, ≤ 72 chars.
- Small, single-purpose commits; a series of reviewable commits beats one
  large one.
- Body only when the *why* is not obvious from the subject.
- Never mix unrelated areas in one commit.

## Pull requests

Title follows the commit convention and carries the issue number:

```text
<type>(#N): <short description>
```

Body template:

```markdown
## Summary

What changed and why, in a few lines.

## How to test

Copy-pasteable steps: working directory, exact commands, expected output
or exit codes.

## Closes #N

## Out of scope

Anything you noticed and deliberately did not touch, with where it is
tracked.
```

Rules:

- CI (test suite + lint) must pass before merge.
- After opening the PR, comment the link on the issue
  (`gh issue comment <n> --body "PR: <url>"`).
- Squash-merge keeps `main` one commit per issue.

## Versions, tags and releases

Versions follow [Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.
Tags are named `vX.Y.Z`, annotated (`git tag -a`), and immutable once pushed.

What each bump means in this repo:

| Bump | When |
|---|---|
| Patch (`0.1.0` → `0.1.1`) | Bug fix, docs fix, no behavior change |
| Minor (`0.1.0` → `0.2.0`) | New feature, backwards compatible (new command, new flag) |
| Major (`1.2.3` → `2.0.0`) | Breaking change (renamed command, changed `job.yaml` shape) |

While `MAJOR` is `0`, breaking changes land as minor bumps.

Rules:

- The commit a tag points at must declare the same version in
  `pyproject.toml` (`version = "X.Y.Z"`). Never tag a commit where they
  disagree.
- Never move or delete a tag after pushing it. A wrong release is fixed
  by a new patch version, not by rewriting the tag.
- Every release goes through an issue and a PR, like any other change.

## Examples must run

Anything under `examples/` is a standing promise: it runs green as
committed. If you touch an example (or the code path it exercises), re-run
its smoke on at least one provider before opening the PR and paste the
`done` line with the resulting metrics into the PR body.

## Security invariants — do not break these

These are the properties the tool is built on. A PR that weakens any of
them will not merge, even if green:

- **Credentials stay home.** `~/.kaggle/kaggle.json`, OAuth caches and
  tokens never enter the repo, the logs, or the ledger. Probes report
  presence and API validity, never secret values.
- **Fail closed on auth.** Missing or rejected credentials stop the run
  with a clear error. No silent fallback, no auto-confirm: `run` always
  requires explicit `--yes`.
- **Deterministic, auditable execution.** Every remote step is built as an
  explicit argv list (no shell strings), printed before it runs, and
  recorded in `runs/<id>/` with a manifest (seed, spec hash, git sha).
- **Retry only what is idempotent.** Setup steps (mkdir, upload, install)
  may retry; the main execution runs exactly once per `run`.
- **Never execute fetched content.** The default `trem skill install` uses
  the Markdown file vendored in the package, offline. `--from <url>` is an
  explicit opt-in download, and downloaded content is never executed.
  Training scripts are the user's own code, run where the user pointed.

For a leaked secret or a security concern, do not open a public issue —
rotate the credential first, then contact the maintainer directly.
