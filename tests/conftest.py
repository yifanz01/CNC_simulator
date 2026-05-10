"""Shared fixtures for the reliability suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from cnc_sim import CNCMillingEnv, Scenario, load_scenario


SCEN_DIR = Path(__file__).resolve().parent.parent / "scenarios"


@pytest.fixture(scope="session")
def scenario_dir() -> Path:
    return SCEN_DIR


@pytest.fixture(scope="session")
def nominal_scenario() -> Scenario:
    return load_scenario(SCEN_DIR / "nominal.yaml")


def run_to_completion(
    env: CNCMillingEnv,
    actions: list[dict | None] | None = None,
    max_steps: int | None = None,
) -> int:
    """Drive an env to termination/truncation. Returns the step count."""
    cap = max_steps or env.scenario.simulation.max_steps
    n = 0
    while n < cap:
        a = actions[n] if (actions is not None and n < len(actions)) else None
        _obs, terminated, truncated, _info = env.step(a)
        n += 1
        if terminated or truncated:
            break
    return n
