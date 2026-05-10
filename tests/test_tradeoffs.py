"""Test 6 (§6): the Pareto front in (cycle time, tool life proxy, roughness, energy)
is non-degenerate. No single configuration dominates all others."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from cnc_sim import CNCMillingEnv


def _run_grid_point(scen, n: float, F: float, ap: float, seed: int = 42) -> dict:
    s = scen.model_copy(deep=True)
    s.initial_action.spindle_rpm = float(n)
    s.initial_action.feed_mm_per_min = float(F)
    s.initial_action.axial_depth_mm = float(ap)
    env = CNCMillingEnv(s, seed=seed)
    env.reset()
    n_steps = 0
    energy_j = 0.0
    while True:
        _o, t, tr, _i = env.step(None)
        ts = env.get_true_state()
        energy_j += ts["power_w"] * env.dt
        n_steps += 1
        if t or tr:
            break
    ts = env.get_true_state()
    return {
        "n": n,
        "F": F,
        "ap": ap,
        "alarm": ts["alarm_reason"],
        "cycle_time_s": ts["time_s"],
        "tool_wear_mm": ts["tool_wear_mm"],
        "roughness_ra_mm": ts["roughness_ra_mm"],
        "energy_j": energy_j,
        "completed": ts["alarm_reason"] is None and ts["progress_mm"] >= s.operation.length_mm,
    }


def _is_dominated(p, others, keys) -> bool:
    """p is dominated if any q in others is no worse on all keys and strictly better on one."""
    for q in others:
        if q is p:
            continue
        if all(q[k] <= p[k] for k in keys) and any(q[k] < p[k] for k in keys):
            return True
    return False


@pytest.mark.slow
def test_tradeoff_pareto_nondegenerate(nominal_scenario):
    rpm_values = [4000, 6000, 8000, 12000, 16000]
    feed_values = [600, 1200, 1800, 2400]
    depth_values = [1.0, 2.0, 3.0, 4.5]

    results = []
    for n, F, ap in itertools.product(rpm_values, feed_values, depth_values):
        try:
            r = _run_grid_point(nominal_scenario, n, F, ap)
            if r["completed"]:
                results.append(r)
        except Exception:  # noqa: BLE001
            continue

    assert len(results) >= 10, f"too few completed runs ({len(results)}) for a meaningful Pareto check"

    keys = ("cycle_time_s", "roughness_ra_mm", "energy_j", "tool_wear_mm")
    pareto = [p for p in results if not _is_dominated(p, results, keys)]
    pareto_frac = len(pareto) / len(results)

    # No single configuration dominates everything else
    assert len(pareto) > 1, "Pareto front collapsed to a single point — retune coefficients"
    # Front contains a meaningful fraction (plan: >= 5%)
    assert pareto_frac >= 0.05, f"Pareto front too small: {pareto_frac:.2%}"


@pytest.mark.slow
def test_extreme_parameters_eventually_alarm(nominal_scenario):
    """Increasing any one parameter without limit should eventually trigger an alarm."""
    # Aggressive depth at low rpm should chatter; aggressive feed at deep cut should overload/break
    cases = [
        # (rpm, feed, ap) expected to alarm
        (2000, 1500, 9.0),
        (12000, 4500, 8.0),
        (15000, 4500, 6.0),
    ]
    for n, F, ap in cases:
        r = _run_grid_point(nominal_scenario, n, F, ap)
        assert r["alarm"] is not None, f"no alarm at rpm={n} feed={F} ap={ap}: {r}"
