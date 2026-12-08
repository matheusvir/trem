# trem

Dispatch training scripts to Kaggle and Colab from a versioned CLI.

`trem doctor` reports local runner state.

## Install

Use the tool without cloning:

```sh
uv tool install google-colab-cli
uvx --from git+https://github.com/matheusvir/trem.git trem doctor
```

From source:

```sh
uv sync
uv run trem doctor
```

## Agent protocol

```sh
trem doctor                        # runners and auth first
trem analyze train.py --draft job.yaml
# confirm job.yaml, then
trem plan --config job.yaml
trem run --config job.yaml --script train.py --seed 7 --yes
trem status <run-id>
trem fetch <run-id> --config job.yaml
```

Rules: the `job.yaml` manifest always wins over the `analyze` guess;
`run` never executes without `--yes`; jobs over 12h are refused until
session chaining exists; artifacts and `manifest.json` land in
`runs/<run-id>/`.

Environment: `TREM_COLAB_BIN` and `TREM_KAGGLE_BIN` override the CLI
binaries, `TREM_COLAB_ARGS` adds global flags (example:
`--auth adc -c ~/.colab-cli-oauth-config.json`), `KAGGLE_CONFIG_DIR`
relocates `kaggle.json`. Secrets stay in those files, never in the repo.

The agent skill lives in a separate repo and installs with
`trem skill install` (copies `trem/SKILL.md` to the opencode skills
directory).

## Test

```sh
uv run pytest
```

## Colab smoke test

Requires `google-colab-cli` and one OAuth client per member:

```sh
uv tool install google-colab-cli
trem doctor
```

Expected: `colab: ok (...)`. If it reports unavailable, create
`~/.colab-cli-oauth-config.json` for your account and retry.

Run a single-file script end to end on CPU:

```sh
trem job init
trem analyze train.py --draft job.yaml
trem plan --config job.yaml
trem run --config job.yaml --script train.py --seed 7 --yes
```

Limits of this snapshot: the training script must be a single file
(dependencies from `deps` are installed with the provider package
manager); extra project files are not uploaded. Main outputs belong
under the `{out}` directory from `run_cmd`, or list exact remote paths
in `artifacts`. Keep the VM for inspection with `trem run --keep`,
then `trem fetch <run-id>` later.

## Kaggle smoke test

Authenticate once (OAuth, browser flow):

```sh
kaggle auth login
trem doctor
```

Expected: `kaggle: ok`. The check calls the API, so a stale
`~/.kaggle/kaggle.json` shadows the login — move it aside if the
doctor reports rejected credentials.

Expected: `kaggle: ok`. Then run a single-file CPU job:

```sh
trem run --config job.yaml --script train.py --seed 7 --yes --provider kaggle
```

`trem run` pushes a kernel named `trem-<run-id>`, waits for completion,
downloads `/kaggle/working` into the run directory and writes
`manifest.json`. Interrupting with Ctrl-C leaves the run marked
`running`; collect it later with `trem fetch <run-id> --config job.yaml`.
Note: unlike Colab, Kaggle outputs land flat in the run directory,
without subdirectory structure.
