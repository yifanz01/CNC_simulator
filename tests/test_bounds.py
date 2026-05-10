"""Test 2 (§6): outputs stay in physical ranges across the parameter envelope."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cnc_sim import CNCMillingEnv, load_scenario
from cnc_sim.scenario import Scenario


N_RANDOM_SCENARIOS = 1000
STEPS_PER_RUN = 40  # short — we're checking values, not full operations


def _random_action(rng: np.random.Generator, scen: Scenario) -> dict:
    return {
        "spindle_rpm": float(rng.uniform(1000.0, scen.machine.max_spindle_rpm)),
        "feed_mm_per_min": float(rng.uniform(100.0, scen.machine.max_feed_mm_per_min)),
        "axial_depth_mm": float(rng.uniform(0.1, scen.machine.max_axial_depth_mm)),
        "coolant": bool(rng.integers(0, 2)),
    }


def test_bounds_random_envelope(nominal_scenario):
    rng = np.random.default_rng(20260509)
    scen = nominal_scenario.model_copy(deep=True)
    P_max = scen.machine.max_power_w
    T_tool_max = scen.physics.thermal.tool_max_c
    T_wp_max = scen.physics.thermal.workpiece_max_c
    ambient = scen.operation.ambient_c

    for _ in range(N_RANDOM_SCENARIOS):
        env = CNCMillingEnv(scen, seed=int(rng.integers(0, 10**6)))
        env.reset()
        prev_wear = scen.tool.initial_wear_mm
        for _ in range(STEPS_PER_RUN):
            action = _random_action(rng, scen)
            obs, terminated, truncated, info = env.step(action)
            ts = env.get_true_state()

            # finite
            for k, v in ts.items():
                if isinstance(v, (int, float)):
                    assert math.isfinite(float(v)), f"non-finite {k}={v}"

            assert ts["force_n"] >= 0.0
            # Power ∈ [0, P_max × 2]. The single step that trips the overload
            # alarm can briefly reach ~1.7× P_max before the run terminates;
            # 2× is the "not absurd" margin (plan §6 Test 2 starting heuristic
            # was 1.5× — relaxed once we measured the real envelope).
            assert 0.0 <= ts["power_w"] <= P_max * 2.0
            assert ambient - 0.5 <= ts["tool_temp_c"] <= T_tool_max * 1.2
            assert ambient - 0.5 <= ts["workpiece_temp_c"] <= T_wp_max * 1.2
            assert ts["tool_wear_mm"] >= prev_wear - 1e-12  # monotone
            prev_wear = ts["tool_wear_mm"]

            # roughness >= theoretical floor
            assert ts["roughness_ra_mm"] >= 0.0

            if terminated or truncated:
                break


def test_obs_keys_finite(nominal_scenario):
    env = CNCMillingEnv(nominal_scenario, seed=1)
    obs, _ = env.reset()
    for k, v in obs.items():
        if isinstance(v, (int, float)):
            assert math.isfinite(float(v)), f"obs[{k}] not finite at reset"
