# trem

Run a Python training script on Kaggle or Colab hardware, from your terminal.
`trem` uploads the script, runs it on a fresh VM or kernel, waits for it,
and brings back the artifacts with a manifest (seed, git sha, machine).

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

Kaggle:

```sh
kaggle auth login
```

If `trem doctor` reports rejected credentials, move aside a stale
`~/.kaggle/kaggle.json`. It shadows the login.

Colab: create your own OAuth client (Google Cloud Console, Desktop app
type) and save it as `~/.colab-cli-oauth-config.json`.

Check both:

```sh
trem doctor
```

## Run something

```sh
trem job init
trem analyze train.py --draft job.yaml
# edit job.yaml: accelerator, artifacts, run_cmd
trem plan --config job.yaml
trem run --config job.yaml --script train.py --seed 7 --yes
# artifacts + manifest.json land in runs/<run-id>/
trem status <run-id>
trem fetch <run-id> --config job.yaml
```

The `job.yaml` manifest wins over the `analyze` guess. `run` needs
`--yes`. Jobs over 12h are refused.

## Limits

- Single-file scripts; dependencies come from `deps` (`requirements.txt`).
- Kaggle outputs land flat in the run directory.
- Credentials stay local, never in the repo.

## Agent skill

```sh
trem skill install
```

Copies the agent skill to your opencode skills directory.

## Test

```sh
uv run pytest
```
