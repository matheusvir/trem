"""Choose where a job runs: provider, machine, session strategy."""

from __future__ import annotations

from dataclasses import dataclass, field

# Approximate VRAM per machine, used only for fit warnings.
MACHINE_VRAM_GB = {"cpu": 0, "t4": 16, "l4": 22, "g4": 16, "a100": 40, "h100": 80, "tpu": 16}
ACCELERATOR_MACHINE = {
    "none": "cpu",
    "gpu-t4": "t4",
    "gpu-l4": "l4",
    "gpu-g4": "g4",
    "gpu-a100": "a100",
    "gpu-h100": "h100",
    "tpu": "tpu",
}

# Machines each provider can offer; static truth, probes only gate availability.
DEFAULT_GPUS = {
    "colab": ["t4", "l4", "g4", "a100", "h100", "tpu"],
    "kaggle": ["t4"],
}


def default_availability() -> dict:
    return {
        provider: {"available": True, "gpus": list(gpus)} for provider, gpus in DEFAULT_GPUS.items()
    }


class PolicyError(ValueError):
    """No viable placement for this job."""


CHAIN_MESSAGE = (
    "job reaches the 12h single-session limit; set size: light or est_hours < 12 "
    "(session chaining arrives in a later phase)"
)


@dataclass(frozen=True)
class Plan:
    provider: str
    machine: str
    sessions: int = 1
    reason: str = ""
    warnings: list[str] = field(default_factory=list)


def plan(spec, availability: dict) -> Plan:
    """Place a job on the first preferred provider that fits.

    `availability` maps provider name to a mapping with:
    available (bool), gpus (list of machine names), plus optional
    reason (str) explaining why it is down.
    """
    if spec.needs_chain():
        raise PolicyError(CHAIN_MESSAGE)
    failures: list[str] = []
    for provider in spec.provider_pref:
        state = availability.get(provider, {})
        if not state.get("available"):
            failures.append(f"{provider}: {state.get('reason', 'unavailable')}")
            continue
        try:
            machine = _machine_for(spec, state)
        except PolicyError as exc:
            failures.append(f"{provider}: {exc}")
            continue
        return Plan(
            provider=provider,
            machine=machine,
            reason=f"{provider} is first preferred fit for {spec.accelerator}",
        )
    raise PolicyError("no provider fits: " + "; ".join(failures))


def _machine_for(spec, state: dict) -> str:
    if spec.accelerator == "gpu-any":
        for candidate in state.get("gpus", []):
            if MACHINE_VRAM_GB.get(candidate, 0) >= spec.vram_gb:
                return candidate
        raise PolicyError(f"no gpu with {spec.vram_gb}GB vram")
    machine = ACCELERATOR_MACHINE[spec.accelerator]
    if machine != "cpu" and machine not in state.get("gpus", []):
        raise PolicyError(f"{machine} not offered")
    if spec.vram_gb > MACHINE_VRAM_GB[machine]:
        raise PolicyError(f"{machine} has {MACHINE_VRAM_GB[machine]}GB, needs {spec.vram_gb}")
    return machine
