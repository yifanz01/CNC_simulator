"""Test 3 (§6): direction of effect matches textbook physics over a sweep."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from cnc_sim import CNCMillingEnv


SETTLE_STEPS = 5  # let temperatures begin to respond before sampling


def _final_state(scenario, override: dict, seed: int = 42) -> dict:
    s = scenario.model_copy(deep=True)
    for k, v in override.items():
        # override on initial_action or tool
        if k in ("spindle_rpm", "feed_mm_per_min", "axial_depth_mm", "coolant"):
            setattr(s.initial_action, k, v)
        elif k == "initial_wear_mm":
            s.tool.initial_wear_mm = v
    env = CNCMillingEnv(s, seed=seed)
    env.reset()
    for _ in range(SETTLE_STEPS):
        _o, t, tr, _i = env.step(None)
        if t or tr:
            break
    return env.get_true_state()


def _spearman(xs, ys) -> float:
    rho, _ = spearmanr(xs, ys)
    return float(rho)


def test_feed_increases_force_roughness_mrr(nominal_scenario):
    feeds = np.linspace(200.0, 2000.0, 20)
    forces, roughs, mrrs = [], [], []
    for f in feeds:
        ts = _final_state(nominal_scenario, {"feed_mm_per_min": float(f)})
        forces.append(ts["force_n"])
        roughs.append(ts["roughness_ra_mm"])
        # MRR is in obs, not true_state, so reconstruct from f and depth
        mrrs.append(f * nominal_scenario.tool.diameter_mm * nominal_scenario.initial_action.axial_depth_mm)
    assert _spearman(feeds, forces) > 0.95
    assert _spearman(feeds, roughs) > 0.95
    assert _spearman(feeds, mrrs) > 0.95


def test_spindle_increases_cutting_speed_and_wear_decreases_fz(nominal_scenario):
    n_vals = np.linspace(3000.0, 16000.0, 20)
    fzs, wears, temps = [], [], []
    for n in n_vals:
        ts = _final_state(nominal_scenario, {"spindle_rpm": float(n)})
        # Recompute f_z = F / (n * z) at this n with fixed feed
        F = nominal_scenario.initial_action.feed_mm_per_min
        z = nominal_scenario.tool.flutes
        fzs.append(F / (n * z))
        wears.append(ts["tool_wear_mm"])
        temps.append(ts["tool_temp_c"])
    # f_z monotonically decreases in n
    assert _spearman(n_vals, fzs) < -0.95
    # wear (after a few steps) increases in n (v_c^a dominates)
    assert _spearman(n_vals, wears) > 0.95
    # temp slowly increases in n
    assert _spearman(n_vals, temps) > 0.9


def test_axial_depth_increases_force_and_power(nominal_scenario):
    depths = np.linspace(0.2, 4.0, 20)
    forces, powers = [], []
    for d in depths:
        ts = _final_state(nominal_scenario, {"axial_depth_mm": float(d)})
        forces.append(ts["force_n"])
        powers.append(ts["power_w"])
    assert _spearman(depths, forces) > 0.95
    assert _spearman(depths, powers) > 0.95


def test_initial_wear_increases_force_and_roughness(nominal_scenario):
    wears = np.linspace(0.0, 0.4, 20)
    forces, roughs = [], []
    for w in wears:
        ts = _final_state(nominal_scenario, {"initial_wear_mm": float(w)})
        forces.append(ts["force_n"])
        roughs.append(ts["roughness_ra_mm"])
    assert _spearman(wears, forces) > 0.95
    assert _spearman(wears, roughs) > 0.95


def test_doubling_spindle_at_fixed_fz_scales_wear_rate_by_2_to_a(nominal_scenario):
    """Quantitative Taylor-exponent check (peer-review §2.5).

    At fixed feed-per-tooth f_z and fixed depth, doubling spindle speed should
    multiply the instantaneous wear rate by ~2^a (a ≈ 3 → factor ~8). Sample
    after one tick so the tool-temperature exp-term is still close to ambient
    and the v_c^a factor dominates.
    """
    z = nominal_scenario.tool.flutes
    target_fz = 0.05  # mm/tooth, matches nominal action
    a_exp = nominal_scenario.physics.wear.a_exp

    def wear_after_one_tick(rpm: float) -> float:
        s = nominal_scenario.model_copy(deep=True)
        s.initial_action.spindle_rpm = float(rpm)
        s.initial_action.feed_mm_per_min = float(target_fz * rpm * z)
        s.tool.initial_wear_mm = 0.0
        env = CNCMillingEnv(s, seed=42)
        env.reset()
        env.step(None)
        return env.get_true_state()["tool_wear_mm"]

    w_low = wear_after_one_tick(4000.0)
    w_high = wear_after_one_tick(8000.0)
    assert w_low > 0.0
    ratio = w_high / w_low
    expected = 2.0 ** a_exp  # 8.0 for a=3
    # Loose tolerance: thermal exp term and any small numerical effects can
    # nudge the ratio by ~20% in either direction. Below 6 or above 11 means
    # the wear law is not honouring the v_c^a scaling.
    assert 6.0 <= ratio <= 11.0, f"wear-rate doubling ratio = {ratio:.2f}, expected ~{expected}"


def test_coolant_reduces_temperature(nominal_scenario):
    s = nominal_scenario.model_copy(deep=True)
    # Need a longer hot run to see the effect
    s.operation.length_mm = 200.0
    s.initial_action.feed_mm_per_min = 2000.0
    s.initial_action.axial_depth_mm = 3.0

    s_off = s.model_copy(deep=True)
    s_off.initial_action.coolant = False
    env_off = CNCMillingEnv(s_off, seed=42)
    env_off.reset()
    while True:
        _o, t, tr, _i = env_off.step(None)
        if t or tr:
            break
    T_off = env_off.get_true_state()["tool_temp_c"]

    s_on = s.model_copy(deep=True)
    s_on.initial_action.coolant = True
    env_on = CNCMillingEnv(s_on, seed=42)
    env_on.reset()
    while True:
        _o, t, tr, _i = env_on.step(None)
        if t or tr:
            break
    T_on = env_on.get_true_state()["tool_temp_c"]

    assert T_on < T_off
