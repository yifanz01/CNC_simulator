"""Pure physics functions implementing every equation from the plan §3.

All functions are deterministic and side-effect-free. Randomness lives in env.py
and sensors.py. Time integration is forward Euler with the env's fixed dt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


# §3.1 Kinematics ----------------------------------------------------------

def cutting_speed(diameter_mm: float, spindle_rpm: float) -> float:
    """v_c = pi * D * n / 1000 [m/min]."""
    return math.pi * diameter_mm * spindle_rpm / 1000.0


def feed_per_tooth(feed_mm_per_min: float, spindle_rpm: float, flutes: int) -> float:
    """f_z = F / (n * z) [mm/tooth]. Returns 0 when spindle is stopped."""
    if spindle_rpm <= 0 or flutes <= 0:
        return 0.0
    return feed_mm_per_min / (spindle_rpm * flutes)


def material_removal_rate(
    radial_engagement_mm: float,
    axial_depth_mm: float,
    feed_mm_per_min: float,
) -> float:
    """Q = a_e * a_p * F [mm^3/min]."""
    return radial_engagement_mm * axial_depth_mm * feed_mm_per_min


# §3.2 Kienzle force -------------------------------------------------------

def kienzle_force(
    axial_depth_mm: float,
    feed_per_tooth_mm: float,
    wear_mm: float,
    k_c11: float,
    m_c: float,
    alpha_w: float,
    kappa_deg: float = 90.0,
) -> float:
    """Average resultant cutting force F_c [N].

    F_c = k_c1.1 * b * h^(1 - m_c) * phi(W),  phi(W) = 1 + alpha_w * W
    b  = a_p,  h = f_z * sin(kappa).  Flat end mill -> kappa = 90deg -> h = f_z.
    Returns 0 when no chip is being cut (f_z <= 0 or a_p <= 0).
    """
    if axial_depth_mm <= 0.0 or feed_per_tooth_mm <= 0.0:
        return 0.0
    h = feed_per_tooth_mm * math.sin(math.radians(kappa_deg))
    if h <= 0.0:
        return 0.0
    phi = 1.0 + alpha_w * max(wear_mm, 0.0)
    return k_c11 * axial_depth_mm * (h ** (1.0 - m_c)) * phi


# §3.3 Power and torque ----------------------------------------------------

def spindle_power(force_n: float, cutting_speed_m_per_min: float, efficiency: float = 0.8) -> float:
    """P = F_c * v_c / (60 * eta) [W]. v_c in m/min -> /60 -> m/s."""
    eta = max(efficiency, 1e-6)
    return force_n * cutting_speed_m_per_min / (60.0 * eta)


def spindle_torque(force_n: float, diameter_mm: float) -> float:
    """tau = F_c * D/2 [N*mm]. Tool radius is the moment arm for the average force."""
    return force_n * diameter_mm / 2.0


# §3.4 Temperature (first-order thermal lag) ------------------------------

def thermal_step(
    temperature_c: float,
    power_w: float,
    coolant_on: bool,
    ambient_c: float,
    tau_seconds: float,
    gain_k: float,
    coolant_beta: float,
    dt_seconds: float,
) -> float:
    """Advance a first-order thermal lag by dt and return new temperature [°C].

    tau * dT/dt + (T - T_inf) = K * P * (1 - beta * coolant)

    Uses a clamped Euler step. The forward-Euler update is stable for
    dt <= tau (we soft-cap to keep the testbed stable when callers pick
    aggressive dt values; documented in limitations.md).
    """
    drive = gain_k * max(power_w, 0.0) * (1.0 - coolant_beta * (1.0 if coolant_on else 0.0))
    tau = max(tau_seconds, 1e-6)
    dT = (drive - (temperature_c - ambient_c)) / tau
    new_T = temperature_c + dT * dt_seconds
    return max(new_T, ambient_c)


# §3.5 Tool wear (extended Taylor, integrated) ----------------------------

def wear_rate(
    cutting_speed_m_per_min: float,
    feed_per_tooth_mm: float,
    tool_temperature_c: float,
    k_w: float,
    a_exp: float,
    b_exp: float,
    t_ref_c: float,
) -> float:
    """dW/dt [mm/s] = K_W * v_c^a * f_z^b * exp(T_tool / T_ref)."""
    if cutting_speed_m_per_min <= 0.0 or feed_per_tooth_mm <= 0.0:
        return 0.0
    t_ref = max(t_ref_c, 1e-6)
    thermal_factor = math.exp(min(tool_temperature_c / t_ref, 50.0))  # guard against overflow
    return k_w * (cutting_speed_m_per_min ** a_exp) * (feed_per_tooth_mm ** b_exp) * thermal_factor


def wear_step(current_wear_mm: float, dWdt_mm_per_s: float, dt_seconds: float) -> float:
    """Monotone non-decreasing Euler integration of wear."""
    return current_wear_mm + max(dWdt_mm_per_s, 0.0) * dt_seconds


# §3.6 Surface roughness --------------------------------------------------

def theoretical_roughness(feed_per_tooth_mm: float, corner_radius_mm: float) -> float:
    """R_a,theory = f_z^2 / (32 * r_c) [mm]."""
    r = max(corner_radius_mm, 1e-6)
    return (feed_per_tooth_mm * feed_per_tooth_mm) / (32.0 * r)


def surface_roughness(
    ra_theory_mm: float,
    wear_mm: float,
    vibration_rms: float,
    gamma_w: float,
    gamma_v: float,
) -> float:
    """R_a = R_a,theory * (1 + gamma_W * W) * (1 + gamma_V * V_rms)."""
    deg_w = 1.0 + gamma_w * max(wear_mm, 0.0)
    deg_v = 1.0 + gamma_v * max(vibration_rms, 0.0)
    return max(ra_theory_mm, 0.0) * deg_w * deg_v


# §3.7 Vibration RMS (deterministic core) ---------------------------------

def vibration_rms_deterministic(
    force_n: float,
    wear_mm: float,
    v0: float,
    c1: float,
    c2: float,
) -> float:
    """V_rms = V_0 + c_1 * F_c + c_2 * W (Gaussian jitter added by env)."""
    return max(v0 + c1 * max(force_n, 0.0) + c2 * max(wear_mm, 0.0), 0.0)


# §3.8 Chatter risk -------------------------------------------------------

def critical_axial_depth(spindle_rpm: float, ap_min: float, ap_max: float) -> float:
    """A piecewise-plausible critical depth a_p,crit(n).

    No real stability lobe — just a smooth bump that gives the optimization
    a textured landscape. Documented as phenomenological in limitations.md.
    """
    n = max(spindle_rpm, 1.0)
    # Three regions: very low rpm → unstable (low crit), mid rpm → safe,
    # high rpm → tightening again. Centred near 8000 rpm.
    bump = math.exp(-((math.log(n) - math.log(8000.0)) ** 2) / 0.6)
    return ap_min + (ap_max - ap_min) * bump


def chatter_risk(
    axial_depth_mm: float,
    spindle_rpm: float,
    feed_per_tooth_mm: float,
    wear_mm: float,
    ap_crit_min: float,
    ap_crit_max: float,
    fz_ref: float,
    w1: float,
    w2: float,
    w3: float,
) -> float:
    """risk = w1 * a_p / a_p,crit(n) + w2 * f_z / f_z_ref + w3 * W."""
    ap_crit = max(critical_axial_depth(spindle_rpm, ap_crit_min, ap_crit_max), 1e-6)
    fz = max(feed_per_tooth_mm, 0.0)
    fz_r = max(fz_ref, 1e-6)
    return w1 * (axial_depth_mm / ap_crit) + w2 * (fz / fz_r) + w3 * max(wear_mm, 0.0)


# §3.9 Dimensional error --------------------------------------------------

def dimensional_error(
    force_n: float,
    workpiece_temp_c: float,
    ambient_c: float,
    wear_mm: float,
    c_force: float,
    c_thermal: float,
    c_wear: float,
) -> float:
    """delta = c_F * F_c + c_T * (T_wp - T_inf) + c_W * W [mm]."""
    return (
        c_force * force_n
        + c_thermal * (workpiece_temp_c - ambient_c)
        + c_wear * max(wear_mm, 0.0)
    )


# §3.10 Alarm helpers -----------------------------------------------------

def breakage_probability(force_n: float, force_break_n: float, sharpness: float) -> float:
    """P_break = sigmoid(k * (F_c - F_c,break)). Caller decides whether to sample."""
    x = sharpness * (force_n - force_break_n)
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


# Convenience bundle ------------------------------------------------------

@dataclass(frozen=True)
class StepInputs:
    """One time-step's clipped action + integrated state, used by env."""

    spindle_rpm: float
    feed_mm_per_min: float
    axial_depth_mm: float
    radial_engagement_mm: float
    coolant_on: bool
    wear_mm: float
    tool_temp_c: float
    workpiece_temp_c: float
