"""Test 4 (§6): no exceptions, no NaN/Inf across an aggressive random sweep.

This is the test that catches what an RL agent will eventually find.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cnc_sim import CNCMillingEnv


N_RUNS = 5000
STEPS_PER_RUN = 30  # short — we're hunting for crashes, not full operations


def _random_action(rng: np.random.Generator, scen) -> dict:
    """Draw an aggressive random action including the corners."""
    # Mix of envelope-uniform and corner samples
    if rng.random() < 0.15:
        spindle = float(rng.choice([0.0, scen.machine.max_spindle_rpm]))
        feed = float(rng.choice([0.0, scen.machine.max_feed_mm_per_min]))
        depth = float(rng.choice([0.0, scen.machine.max_axial_depth_mm]))
    else:
        spindle = float(rng.uniform(0.0, scen.machine.max_spindle_rpm * 1.05))
        feed = float(rng.uniform(0.0, scen.machine.max_feed_mm_per_min * 1.05))
        depth = float(rng.uniform(0.0, scen.machine.max_axial_depth_mm * 1.05))
    return {
        "spindle_rpm": spindle,
        "feed_mm_per_min": feed,
        "axial_depth_mm": depth,
        "coolant": bool(rng.integers(0, 2)),
    }


@pytest.mark.slow
def test_random_actions_never_crash_or_nan(nominal_scenario):
    rng = np.random.default_rng(0xCAFEBABE)
    failures = 0
    for run_id in range(N_RUNS):
        env = CNCMillingEnv(nominal_scenario, seed=int(rng.integers(0, 10**6)))
        env.reset()
        for _ in range(STEPS_PER_RUN):
            try:
                obs, terminated, truncated, info = env.step(_random_action(rng, nominal_scenario))
            except Exception as e:  # noqa: BLE001
                pytest.fail(f"run {run_id} crashed: {type(e).__name__}: {e}")
            for k, v in obs.items():
                if isinstance(v, (int, float)):
                    if not math.isfinite(float(v)):
                        pytest.fail(f"non-finite obs[{k}]={v} in run {run_id}")
            ts = env.get_true_state()
            for k, v in ts.items():
                if isinstance(v, (int, float)) and not math.isfinite(float(v)):
                    pytest.fail(f"non-finite truth[{k}]={v} in run {run_id}")
            if terminated or truncated:
                break
    assert failures == 0
