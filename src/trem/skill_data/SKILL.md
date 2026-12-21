# trem — dispatch training scripts to Kaggle and Colab

Run training scripts on external runners without editing anything remotely.
The repo under work stays the source of truth; Kaggle and Colab are
throwaway runtimes.

## Protocol

```sh
trem doctor                        # runners and auth first, always
trem analyze train.py --draft job.yaml
# confirm job.yaml by hand, then
trem plan --config job.yaml
trem run --config job.yaml --script train.py --seed 7 --yes
trem status <run-id>
trem fetch <run-id> --config job.yaml
```

Or without cloning trem: `uvx --from git+https://github.com/matheusvir/trem.git trem ...`

## Rules the agent must follow

- The `job.yaml` manifest always wins over the `analyze` guess. When the
  scan is ambiguous (mixed torch + sklearn, no markers), write the
  `job.yaml` yourself instead of guessing: CPU-bound simulation with a
  torch import still declares `accelerator: none`.
- `run` never executes without `--yes`. Show the `plan` output and get
  confirmation first.
- Jobs of 12h or more are refused until session chaining exists. Split the job
  or shrink `est_hours`.
- Long monitoring loops belong in a background subagent (poll with plain
  `trem status <run-id>` and re-run to follow; do not poll in the main
  session). Report back only the run id and the final placement.
- Secrets live in `~/.kaggle/kaggle.json` and the colab OAuth config.
  Never print them, never commit them. `TREM_COLAB_ARGS` carries extra
  global flags (example: `--auth adc -c ~/.colab-cli-oauth-config.json`).

## Failure modes

- `trem doctor` unavailable: fix auth first (`trem doctor` names the
  missing piece per member account). Never work around it.
- Quota exhausted: switch provider via `provider_pref`, do not retry blindly.
- Interrupted `run`: the ledger keeps `status=running`; collect later with
  `trem fetch <run-id> --config job.yaml`. If the Colab VM survived, stop it
  with `trem stop <run-id>`.
- Kaggle wait timeout: `run` exits 124 and leaves the run `running`; resume
  collection with `trem fetch <run-id> --config job.yaml`.
- Multi-file projects: extra project files are not uploaded unless listed
  under `inputs` in `job.yaml` (relative to the job file, paths preserved on
  the runner); main outputs belong under `{out}`.
