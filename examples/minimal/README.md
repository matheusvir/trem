# Minimal example

Trains a logistic regression on the sklearn digits dataset (bundled,
no download) and writes `model.joblib` plus `metrics.json`.

```sh
cd examples/minimal
trem plan --config job.yaml
trem run --config job.yaml --script train.py --seed 7 --yes
```

Expected: `done accuracy=0.9639`, artifacts in `runs/<run-id>/out/`.
Same seed on either provider gives the same accuracy.
