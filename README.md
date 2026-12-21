# trem: run Python training scripts on Kaggle or Colab hardware, from your terminal

Training on someone else's GPU usually means notebooks, browser tabs, and
manual uploads. `trem` replaces that with versioned scripts and one
command per step: it uploads the script, runs it on a fresh VM or kernel,
waits, and brings back the artifacts with a manifest (seed, git sha, machine).
Every step is one deterministic command with a clear exit code, so the loop
can be driven by scripts — or piloted end to end by an AI agent.

## Requirements

- Linux or macOS with [uv](https://astral.sh/uv/) installed
- A Kaggle or Colab account (GPU quotas are per account, jobs are not)

## Install

```sh
uv tool install --from git+https://github.com/matheusvir/trem trem
uv tool install kaggle
uv tool install google-colab-cli
```

Without installing:

```sh
uvx --from git+https://github.com/matheusvir/trem trem doctor
```

## Log in

Kaggle (browser OAuth, once):

```sh
kaggle auth login
```

If `trem doctor` reports rejected credentials, move aside a stale
`~/.kaggle/kaggle.json`. It shadows the login.

Colab: create your own OAuth client (Google Cloud Console, Desktop app
type) and save it as `~/.colab-cli-oauth-config.json`. The first
`colab` command opens the browser.

Check both runners:

```sh
trem doctor
```

## Five minutes to a trained model

The repo ships a runnable example (`examples/minimal`): logistic
regression on the bundled sklearn digits dataset, no downloads.

```sh
cd examples/minimal
trem plan --config job.yaml     # colab cpu, first preferred fit
trem run --config job.yaml --script train.py --seed 7 --yes
```

`trem` provisions a session, installs `requirements.txt`, uploads the
script, runs it with your seed, downloads the artifacts, writes
`manifest.json`, and tears the session down:

```text
done accuracy=0.9639
run 20261209-030727-856d done in runs/20261209-030727-856d
```

Artifacts land in `runs/<run-id>/out/` next to the manifest (seed, git
sha, machine). The same seed on either provider gives the same accuracy.

Add `runs/` to your `.gitignore`: the ledger's own files would otherwise
make every manifest report `git_dirty: true`.

## The job file

Everything `trem` needs to know lives in `job.yaml`, next to your
script. The manifest you confirm always wins over the `analyze` guess.

```yaml
accelerator: none       # none | gpu-t4 | gpu-l4 | gpu-g4 | gpu-a100 | gpu-h100 | gpu-any | tpu
size: light             # light (2h default) | medium (est_hours < 12h) | long (needs chaining)
deps: requirements.txt  # installed on the runner, or null
inputs:                 # extra project files uploaded with the script
  - model.py
  - data/loader.py
artifacts:              # remote paths to bring back
  - out/model.joblib
  - out/metrics.json
provider_pref: [colab, kaggle]
run_cmd: "python train.py --seed {seed} --out {out}"
```

`inputs` paths are relative to `job.yaml` and keep their relative paths on the
runner.

Generate one from any script:

```sh
trem analyze train.py --draft job.yaml   # confirm before use
trem job init                            # blank skeleton instead
```

## Commands

```sh
trem doctor                            # check runners and auth
trem analyze train.py                  # cpu or gpu, and why
trem plan --config job.yaml            # where the job would run
trem job init [path]                   # write a job.yaml skeleton
trem skill install                     # copy the bundled skill
trem run --config job.yaml --script train.py --seed 7 --yes
trem status <run-id>                   # after Ctrl-C, the ledger remembers
trem stop <run-id>                     # stop a Colab session left running
trem quota [--json]                    # Colab compute units, Kaggle GPU/TPU hours
trem fetch <run-id> --config job.yaml  # download artifacts of a run
```

`trem quota` reports the Colab compute-unit balance and usage rate, and
the Kaggle GPU/TPU hours remaining.

`run` never executes without `--yes`. Jobs of 12h or more are refused
until session chaining exists.

## Limits

- Project files: the script plus optional `inputs` (relative to `job.yaml`,
  paths preserved); dependencies come from `deps`. On Kaggle, inputs travel
  inside the generated launcher, so keep them small — large datasets belong
  in a Kaggle dataset.
- Artifacts must be relative paths inside the run directory.
- Kaggle outputs land flat in the run directory.
- Credentials stay local (`~/.kaggle`, `~/.colab-cli-oauth-config.json`),
  never in the repo.

## Agent skill

```sh
trem skill install
```

Copies the agent skill to your opencode skills directory, using the copy
vendored in the package. Pass `--from <url>` to install a custom skill
instead.

## Development

```sh
uv sync
uv run pytest
```

MIT. See `LICENSE`.
