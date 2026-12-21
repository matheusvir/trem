# Multi-file example

Splits the project across files: `train.py` imports `helper.py`, which is
listed under `inputs` in `job.yaml` and uploaded with its relative path
preserved.

```sh
cd examples/inputs
trem plan --config job.yaml
trem run --config job.yaml --script train.py --seed 7 --yes
```

Expected: `done value=14`, with `out/metrics.json` in `runs/<run-id>/out/`.
