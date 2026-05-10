"""Unit tests for the pure physics functions in cnc_sim.physics."""

from __future__ import annotations

import math

import pytest

from cnc_sim import physics as ph


# §3.1 Kinematics ----------------------------------------------------------

def test_cutting_speed_handbook():
    # D=10mm, n=10000rpm  ->  v_c = pi * 10 * 10000 / 1000 = 100*pi m/min
    assert ph.cutting_speed(10.0, 10000.0) == pytest.approx(100.0 * math.pi)


def test_cutting_speed_monotone_in_rpm():
    speeds = [ph.cutting_speed(10.0, n) for n in (1000, 5000, 10000, 18000)]
    assert speeds == sorted(speeds)


def test_feed_per_tooth_handbook():
    # F=2000 mm/min, n=10000 rpm, z=4 -> f_z = 0.05 mm/tooth
    assert ph.feed_per_tooth(2000.0, 10000.0, 4) == pytest.approx(0.05)


def test_feed_per_tooth_zero_rpm_safe():
    assert ph.feed_per_tooth(2000.0, 0.0, 4) == 0.0


def test_mrr_product():
    assert ph.material_removal_rate(10.0, 2.0, 1500.0) == pytest.approx(30000.0)


# §3.2 Kienzle force -------------------------------------------------------

def test_kienzle_handbook_aluminium():
    # k_c11=800, m_c=0.25, alpha_W=2.0, a_p=2, f_z=0.05, W=0
    F = ph.kienzle_force(2.0, 0.05, 0.0, k_c11=800.0, m_c=0.25, alpha_w=2.0)
    expected = 800.0 * 2.0 * (0.05 ** 0.75)  # phi(0)=1
    assert F == pytest.approx(expected)
    assert F > 0


def test_kienzle_zero_chip_zero_force():
    assert ph.kienzle_force(0.0, 0.05, 0.0, 800.0, 0.25, 2.0) == 0.0
    assert ph.kienzle_force(2.0, 0.0, 0.0, 800.0, 0.25, 2.0) == 0.0


def test_kienzle_monotone_in_feed_and_depth_and_wear():
    base = ph.kienzle_force(2.0, 0.05, 0.0, 800.0, 0.25, 2.0)
    assert ph.kienzle_force(2.0, 0.10, 0.0, 800.0, 0.25, 2.0) > base
    assert ph.kienzle_force(4.0, 0.05, 0.0, 800.0, 0.25, 2.0) > base
    assert ph.kienzle_force(2.0, 0.05, 0.3, 800.0, 0.25, 2.0) > base


# §3.3 Power and torque ----------------------------------------------------

def test_power_formula():
    P = ph.spindle_power(force_n=200.0, cutting_speed_m_per_min=300.0, efficiency=0.8)
    assert P == pytest.approx(200.0 * 300.0 / (60.0 * 0.8))


def test_torque_uses_radius():
    assert ph.spindle_torque(100.0, 10.0) == pytest.approx(500.0)


# §3.4 Temperature lag -----------------------------------------------------

def test_thermal_step_warms_under_power():
    T1 = ph.thermal_step(
        temperature_c=25.0, power_w=2000.0, coolant_on=False,
        ambient_c=25.0, tau_seconds=20.0, gain_k=0.05,
        coolant_beta=0.6, dt_seconds=0.05,
    )
    assert T1 > 25.0


def test_thermal_step_coolant_reduces_drive():
    no_coolant = ph.thermal_step(25.0, 2000.0, False, 25.0, 20.0, 0.05, 0.6, 0.05)
    with_coolant = ph.thermal_step(25.0, 2000.0, True, 25.0, 20.0, 0.05, 0.6, 0.05)
    assert with_coolant < no_coolant


def test_thermal_step_steady_state_approaches_drive():
    # Long run: T should approach ambient + K*P*(1-beta*0)
    T = 25.0
    for _ in range(20000):
        T = ph.thermal_step(T, 2000.0, False, 25.0, 20.0, 0.05, 0.6, 0.05)
    assert T == pytest.approx(25.0 + 0.05 * 2000.0, rel=1e-3)


def test_thermal_step_never_below_ambient():
    T = ph.thermal_step(15.0, 0.0, True, 25.0, 20.0, 0.05, 0.6, 0.05)
    assert T >= 25.0


# §3.5 Tool wear -----------------------------------------------------------

def test_wear_rate_increases_with_speed_and_temp():
    base = ph.wear_rate(200.0, 0.05, 200.0, 1e-10, 3.0, 0.5, 300.0)
    assert ph.wear_rate(400.0, 0.05, 200.0, 1e-10, 3.0, 0.5, 300.0) > base
    assert ph.wear_rate(200.0, 0.05, 400.0, 1e-10, 3.0, 0.5, 300.0) > base


def test_wear_step_monotone_nondecreasing():
    W = 0.1
    W_next = ph.wear_step(W, dWdt_mm_per_s=-1e-3, dt_seconds=0.05)  # negative rate clipped
    assert W_next == W
    W_next2 = ph.wear_step(W, 1e-3, 0.05)
    assert W_next2 > W


def test_wear_rate_zero_when_no_cut():
    assert ph.wear_rate(0.0, 0.05, 200.0, 1e-10, 3.0, 0.5, 300.0) == 0.0
    assert ph.wear_rate(200.0, 0.0, 200.0, 1e-10, 3.0, 0.5, 300.0) == 0.0


# §3.6 Roughness -----------------------------------------------------------

def test_theoretical_roughness_handbook():
    # f_z = 0.05 mm, r_c = 0.5 mm  -> 0.05^2 / (32*0.5) = 1.5625e-4 mm
    Ra = ph.theoretical_roughness(0.05, 0.5)
    assert Ra == pytest.approx(0.05 * 0.05 / 16.0)


def test_roughness_grows_with_wear_and_vibration():
    base = ph.surface_roughness(1e-4, 0.0, 0.0, gamma_w=10.0, gamma_v=2.0)
    assert ph.surface_roughness(1e-4, 0.3, 0.0, 10.0, 2.0) > base
    assert ph.surface_roughness(1e-4, 0.0, 0.5, 10.0, 2.0) > base


# §3.7 Vibration -----------------------------------------------------------

def test_vibration_grows_with_force_and_wear():
    base = ph.vibration_rms_deterministic(0.0, 0.0, v0=0.05, c1=1e-4, c2=0.5)
    assert ph.vibration_rms_deterministic(500.0, 0.0, 0.05, 1e-4, 0.5) > base
    assert ph.vibration_rms_deterministic(0.0, 0.3, 0.05, 1e-4, 0.5) > base


def test_vibration_nonnegative():
    v = ph.vibration_rms_deterministic(-100.0, -1.0, 0.0, 1e-4, 0.5)
    assert v >= 0.0


# §3.8 Chatter risk --------------------------------------------------------

def test_critical_depth_peak_in_safe_band():
    crit_safe = ph.critical_axial_depth(8000.0, ap_min=1.0, ap_max=10.0)
    crit_low = ph.critical_axial_depth(1000.0, ap_min=1.0, ap_max=10.0)
    crit_high = ph.critical_axial_depth(18000.0, ap_min=1.0, ap_max=10.0)
    assert crit_safe > crit_low
    assert crit_safe > crit_high


def test_chatter_risk_grows_with_depth_and_feed_and_wear():
    base = ph.chatter_risk(2.0, 8000.0, 0.05, 0.0, 1.0, 10.0, 0.05, 1.0, 0.5, 0.5)
    assert ph.chatter_risk(8.0, 8000.0, 0.05, 0.0, 1.0, 10.0, 0.05, 1.0, 0.5, 0.5) > base
    assert ph.chatter_risk(2.0, 8000.0, 0.10, 0.0, 1.0, 10.0, 0.05, 1.0, 0.5, 0.5) > base
    assert ph.chatter_risk(2.0, 8000.0, 0.05, 0.3, 1.0, 10.0, 0.05, 1.0, 0.5, 0.5) > base


# §3.9 Dimensional error ---------------------------------------------------

def test_dimensional_error_signs():
    delta = ph.dimensional_error(
        force_n=200.0, workpiece_temp_c=60.0, ambient_c=25.0, wear_mm=0.1,
        c_force=1e-4, c_thermal=2e-4, c_wear=1e-2,
    )
    assert delta > 0


# §3.10 Breakage probability -----------------------------------------------

def test_breakage_probability_bounds():
    p_low = ph.breakage_probability(force_n=10.0, force_break_n=5000.0, sharpness=0.01)
    p_high = ph.breakage_probability(force_n=10000.0, force_break_n=5000.0, sharpness=0.01)
    assert 0.0 <= p_low < 0.05
    assert 0.95 < p_high <= 1.0


def test_breakage_probability_monotone():
    forces = [100, 1000, 5000, 6000, 7000]
    probs = [ph.breakage_probability(f, 5000.0, 0.01) for f in forces]
    assert probs == sorted(probs)
