import pytest

from trem import job, policy

COLAB_T4 = {"available": True, "gpus": ["t4"]}
KAGGLE_T4 = {"available": True, "gpus": ["t4"]}
DOWN = {"available": False, "reason": "no quota"}


def spec(**kw):
    base = {"size": "light", "run_cmd": "python train.py --seed {seed}"}
    return job.validate({**base, **kw})


def test_cpu_goes_to_first_preferred():
    plan = policy.plan(spec(), {"colab": COLAB_T4, "kaggle": KAGGLE_T4})
    assert (plan.provider, plan.machine) == ("colab", "cpu")


def test_gpu_falls_through_when_down():
    plan = policy.plan(
        spec(accelerator="gpu-t4", vram_gb=12),
        {"colab": DOWN, "kaggle": KAGGLE_T4},
    )
    assert (plan.provider, plan.machine) == ("kaggle", "t4")


def test_none_available_errors():
    with pytest.raises(policy.PolicyError, match="no provider fits"):
        policy.plan(spec(), {"colab": DOWN, "kaggle": DOWN})


def test_long_job_rejected_until_chain():
    with pytest.raises(policy.PolicyError, match="12h"):
        policy.plan(spec(size="long"), {"colab": COLAB_T4, "kaggle": KAGGLE_T4})


def test_vram_overflow_rejected():
    with pytest.raises(policy.PolicyError, match="no provider fits"):
        policy.plan(
            spec(accelerator="gpu-t4", vram_gb=64),
            {"colab": COLAB_T4, "kaggle": KAGGLE_T4},
        )


def test_gpu_any_picks_fitting():
    plan = policy.plan(
        spec(accelerator="gpu-any", vram_gb=20),
        {"colab": {"available": True, "gpus": ["t4", "l4"]}, "kaggle": KAGGLE_T4},
    )
    assert (plan.provider, plan.machine) == ("colab", "l4")
