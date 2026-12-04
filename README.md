# trem

Dispatch training scripts to Kaggle and Colab from a versioned CLI.

`trem doctor` reports local runner state.

## Install

```sh
uv sync
uv run trem doctor
```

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

Requires `~/.kaggle/kaggle.json` with username and key (phone-verified
account for GPU). Check first:

```sh
trem doctor
```

Expected: `kaggle: ok (<username>)`. Then run a single-file CPU job:

```sh
trem run --config job.yaml --script train.py --seed 7 --yes --provider kaggle
```

`trem run` pushes a kernel named `trem-<run-id>`, waits for completion,
downloads `/kaggle/working` into the run directory and writes
`manifest.json`. Interrupting with Ctrl-C leaves the run marked
`running`; collect it later with `trem fetch <run-id> --config job.yaml`.
