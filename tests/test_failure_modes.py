"""Test 5 (§6): each alarm type fires when a hand-crafted scenario asks for it."""

from __future__ import annotations

from pathlib import Path

import pytest

from cnc_sim import CNCMillingEnv, Scenario, load_scenario


SCEN_DIR = Path(__file__).resolve().parent.parent / "scenarios"


def _run_until_done(env: CNCMillingEnv, max_steps: int = 50000) -> tuple[str | None, int]:
    n = 0
    while n < max_steps:
        _obs, terminated, truncated, info = env.step(None)
        n += 1
        if terminated or truncated:
            return env.get_true_state()["alarm_reason"], n
    return None, n


def _override(scen: Scenario, **kwargs) -> Scenario:
    s = scen.model_copy(deep=True)
    for k, v in kwargs.items():
        if k in ("spindle_rpm", "feed_mm_per_min", "axial_depth_mm", "coolant"):
            setattr(s.initial_action, k, v)
        elif k == "length_mm":
            s.operation.length_mm = v
        elif k == "initial_wear_mm":
            s.tool.initial_wear_mm = v
        elif k == "max_power_w":
            s.machine.max_power_w = v
        elif k == "breakage_force_n":
            s.tool.breakage_force_n = v
        elif k == "breakage_sharpness":
            s.tool.breakage_sharpness = v
    return s


# -- Overload: deep, slow cut at low power limit ----------------------------

def test_overload_alarm_fires():
    base = load_scenario(SCEN_DIR / "nominal.yaml")
    s = _override(
        base,
        spindle_rpm=12000,
        feed_mm_per_min=4000,
        axial_depth_mm=8.0,
        max_power_w=1500.0,  # low limit so overload is unavoidable
        length_mm=200.0,
    )
    env = CNCMillingEnv(s, seed=11)
    env.reset()
    reason, _ = _run_until_done(env)
    assert reason == "overload"


# -- Breakage: very low breakage threshold + high force ---------------------

def test_breakage_alarm_fires():
    base = load_scenario(SCEN_DIR / "nominal.yaml")
    s = _override(
        base,
        spindle_rpm=10000,
        feed_mm_per_min=3500,
        axial_depth_mm=6.0,
        breakage_force_n=300.0,  # easy to exceed
        breakage_sharpness=0.5,  # sharp transition -> p ~ 1 quickly
        length_mm=400.0,
    )
    env = CNCMillingEnv(s, seed=2)
    env.reset()
    reason, _ = _run_until_done(env)
    assert reason == "breakage"


# -- Chatter: high a_p at low rpm (outside the safe band) -------------------

def test_chatter_alarm_fires():
    base = load_scenario(SCEN_DIR / "nominal.yaml")
    s = _override(
        base,
        spindle_rpm=2000,
        feed_mm_per_min=1500,
        axial_depth_mm=8.0,
        length_mm=200.0,
    )
    env = CNCMillingEnv(s, seed=5)
    env.reset()
    reason, _ = _run_until_done(env)
    assert reason == "chatter"


# -- Thermal: covered by the coolant_failure scenario ----------------------

def test_thermal_alarm_fires_in_coolant_failure_scenario():
    s = load_scenario(SCEN_DIR / "coolant_failure.yaml")
    env = CNCMillingEnv(s, seed=s.simulation.seed)
    env.reset()
    reason, _ = _run_until_done(env)
    assert reason == "thermal"


# -- Healthy scenarios should not trigger alarms ---------------------------

@pytest.mark.parametrize("seed", list(range(100)))
def test_nominal_no_alarms(seed):
    s = load_scenario(SCEN_DIR / "nominal.yaml")
    env = CNCMillingEnv(s, seed=seed)
    env.reset()
    reason, _ = _run_until_done(env)
    assert reason is None
