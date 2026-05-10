"""CNCMillingEnv — the core simulator class.

Reward-agnostic by design: step() returns observation + termination info, and
gym_wrapper computes reward. See cnc_testbed_plan.md §4.2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cnc_sim import physics
from cnc_sim.alarms import AlarmReport, evaluate_alarms
from cnc_sim.scenario import Scenario
from cnc_sim.sensors import add_sensor_noise


# Channels whose names are stable across the simulator (logger column order,
# observation keys, monotonicity tests).
TIME_SERIES_COLUMNS: tuple[str, ...] = (
    "step",
    "time_s",
    "progress_mm",
    "spindle_rpm",
    "feed_mm_per_min",
    "axial_depth_mm",
    "coolant",
    "cutting_speed_m_per_min",
    "feed_per_tooth_mm",
    "mrr_mm3_per_min",
    "force_n",
    "torque_n_mm",
    "power_w",
    "tool_temp_c",
    "workpiece_temp_c",
    "tool_wear_mm",
    "vibration_rms",
    "chatter_risk",
    "roughness_ra_mm",
    "dimensional_error_mm",
    "alarm_overload",
    "alarm_breakage",
    "alarm_chatter",
    "alarm_thermal",
    "obs_force_n",
    "obs_power_w",
    "obs_vibration_rms",
    "obs_tool_temp_c",
    "obs_workpiece_temp_c",
)


@dataclass
class _State:
    step: int = 0
    time_s: float = 0.0
    progress_mm: float = 0.0
    tool_wear_mm: float = 0.0
    tool_temp_c: float = 25.0
    workpiece_temp_c: float = 25.0
    last_force_n: float = 0.0
    last_power_w: float = 0.0
    last_torque_n_mm: float = 0.0
    last_v_rms: float = 0.0
    last_chatter_risk: float = 0.0
    last_roughness_mm: float = 0.0
    last_dimensional_error_mm: float = 0.0
    last_action: dict[str, Any] = field(default_factory=dict)
    last_alarms: AlarmReport = field(default_factory=AlarmReport)
    terminated: bool = False
    truncated: bool = False
    alarm_reason: str | None = None


class CNCMillingEnv:
    """Single milling operation, fixed-dt forward-Euler simulation."""

    def __init__(self, scenario: Scenario, seed: int | None = None) -> None:
        self.scenario = scenario
        seed_value = seed if seed is not None else scenario.simulation.seed
        self._seed = int(seed_value)
        self.rng: np.random.Generator = np.random.default_rng(self._seed)
        self.dt: float = scenario.simulation.dt_seconds
        self._state = _State()

    # Public API -----------------------------------------------------------

    def reset(self, seed: int | None = None) -> tuple[dict[str, float], dict[str, Any]]:
        if seed is not None:
            self._seed = int(seed)
        self.rng = np.random.default_rng(self._seed)
        scen = self.scenario
        self._state = _State(
            tool_wear_mm=scen.tool.initial_wear_mm,
            tool_temp_c=scen.operation.ambient_c,
            workpiece_temp_c=scen.operation.ambient_c,
            last_action={
                "spindle_rpm": scen.initial_action.spindle_rpm,
                "feed_mm_per_min": scen.initial_action.feed_mm_per_min,
                "axial_depth_mm": scen.initial_action.axial_depth_mm,
                "coolant": scen.initial_action.coolant,
            },
        )
        obs, info = self._observe(zero_step=True)
        return obs, info

    def step(
        self, action: dict[str, Any] | None = None
    ) -> tuple[dict[str, float], bool, bool, dict[str, Any]]:
        if self._state.terminated or self._state.truncated:
            obs, info = self._observe(zero_step=False)
            return obs, self._state.terminated, self._state.truncated, info

        a = self._merge_and_clip_action(action)
        self._state.last_action = a
        self._advance(a)

        obs, info = self._observe(zero_step=False)
        return obs, self._state.terminated, self._state.truncated, info

    def get_true_state(self) -> dict[str, Any]:
        s = self._state
        return {
            "step": s.step,
            "time_s": s.time_s,
            "progress_mm": s.progress_mm,
            "tool_wear_mm": s.tool_wear_mm,
            "tool_temp_c": s.tool_temp_c,
            "workpiece_temp_c": s.workpiece_temp_c,
            "force_n": s.last_force_n,
            "power_w": s.last_power_w,
            "torque_n_mm": s.last_torque_n_mm,
            "vibration_rms": s.last_v_rms,
            "chatter_risk": s.last_chatter_risk,
            "roughness_ra_mm": s.last_roughness_mm,
            "dimensional_error_mm": s.last_dimensional_error_mm,
            "alarm_overload": s.last_alarms.overload,
            "alarm_breakage": s.last_alarms.breakage,
            "alarm_chatter": s.last_alarms.chatter,
            "alarm_thermal": s.last_alarms.thermal,
            "alarm_reason": s.alarm_reason,
            "terminated": s.terminated,
            "truncated": s.truncated,
        }

    def render(self) -> None:
        """Minimal text snapshot. Visualization is intentionally out of v1 scope."""
        s = self._state
        print(
            f"[step {s.step:5d}  t={s.time_s:6.2f}s  prog={s.progress_mm:7.2f}/"
            f"{self.scenario.operation.length_mm}mm  "
            f"F={s.last_force_n:6.0f}N  P={s.last_power_w:6.0f}W  "
            f"W={s.tool_wear_mm:.4f}mm  Ttool={s.tool_temp_c:5.1f}C  "
            f"Ra={s.last_roughness_mm*1000:5.2f}um  alarm={s.alarm_reason}]"
        )

    def close(self) -> None:
        return None

    # Internals -----------------------------------------------------------

    def _merge_and_clip_action(self, action: dict[str, Any] | None) -> dict[str, Any]:
        scen = self.scenario
        prev = self._state.last_action
        a = dict(prev)
        if action:
            for k in ("spindle_rpm", "feed_mm_per_min", "axial_depth_mm", "coolant"):
                if k in action:
                    a[k] = action[k]
        a["spindle_rpm"] = float(np.clip(a["spindle_rpm"], 0.0, scen.machine.max_spindle_rpm))
        a["feed_mm_per_min"] = float(
            np.clip(a["feed_mm_per_min"], 0.0, scen.machine.max_feed_mm_per_min)
        )
        a["axial_depth_mm"] = float(
            np.clip(a["axial_depth_mm"], 0.0, scen.machine.max_axial_depth_mm)
        )
        a["coolant"] = bool(a["coolant"])
        return a

    def _advance(self, a: dict[str, Any]) -> None:
        scen = self.scenario
        s = self._state
        D = scen.tool.diameter_mm
        z = scen.tool.flutes
        radial = D  # full slot engagement, §2.1

        # 1-2. Kinematics
        v_c = physics.cutting_speed(D, a["spindle_rpm"])
        f_z = physics.feed_per_tooth(a["feed_mm_per_min"], a["spindle_rpm"], z)

        # 3. Force
        F_c = physics.kienzle_force(
            axial_depth_mm=a["axial_depth_mm"],
            feed_per_tooth_mm=f_z,
            wear_mm=s.tool_wear_mm,
            k_c11=scen.material.k_c11,
            m_c=scen.material.m_c,
            alpha_w=scen.material.alpha_w,
        )

        # 4. Power, torque
        P = physics.spindle_power(F_c, v_c, scen.machine.efficiency)
        tau = physics.spindle_torque(F_c, D)

        # 5. Temperatures (drive split between tool and workpiece via gain_k)
        therm = scen.physics.thermal
        tool_temp_new = physics.thermal_step(
            s.tool_temp_c,
            P,
            a["coolant"],
            scen.operation.ambient_c,
            therm.tool_tau_seconds,
            therm.tool_gain_k,
            therm.coolant_beta,
            self.dt,
        )
        wp_temp_new = physics.thermal_step(
            s.workpiece_temp_c,
            P,
            a["coolant"],
            scen.operation.ambient_c,
            therm.workpiece_tau_seconds,
            therm.workpiece_gain_k,
            therm.coolant_beta,
            self.dt,
        )

        # 6. Wear (uses pre-update tool temp — Euler explicit)
        dWdt = physics.wear_rate(
            v_c, f_z, s.tool_temp_c,
            scen.physics.wear.k_w,
            scen.physics.wear.a_exp,
            scen.physics.wear.b_exp,
            scen.physics.wear.t_ref_c,
        )
        wear_new = physics.wear_step(s.tool_wear_mm, dWdt, self.dt)

        # 7. Vibration RMS (deterministic + truth-model jitter)
        v_rms_det = physics.vibration_rms_deterministic(
            F_c, s.tool_wear_mm,
            scen.physics.vibration.v0,
            scen.physics.vibration.c1,
            scen.physics.vibration.c2,
        )
        proc_std = scen.sensors.process_vibration_std
        jitter = float(self.rng.normal(0.0, proc_std)) if proc_std > 0.0 else 0.0
        v_rms_truth = max(v_rms_det + jitter, 0.0)

        # 8. Roughness
        ra_theory = physics.theoretical_roughness(f_z, scen.tool.corner_radius_mm)
        ra = physics.surface_roughness(
            ra_theory,
            s.tool_wear_mm,
            v_rms_truth,
            scen.physics.roughness.gamma_w,
            scen.physics.roughness.gamma_v,
        )

        # 9. Dimensional error
        delta = physics.dimensional_error(
            F_c, wp_temp_new, scen.operation.ambient_c, wear_new,
            scen.physics.dimensional.c_force,
            scen.physics.dimensional.c_thermal,
            scen.physics.dimensional.c_wear,
        )

        # 10. Chatter risk
        risk = physics.chatter_risk(
            a["axial_depth_mm"],
            a["spindle_rpm"],
            f_z,
            s.tool_wear_mm,
            scen.physics.chatter.ap_crit_min,
            scen.physics.chatter.ap_crit_max,
            scen.physics.chatter.fz_ref,
            scen.physics.chatter.w1,
            scen.physics.chatter.w2,
            scen.physics.chatter.w3,
        )

        # 11. Alarms
        alarms = evaluate_alarms(
            power_w=P,
            force_n=F_c,
            chatter_risk=risk,
            tool_temp_c=tool_temp_new,
            workpiece_temp_c=wp_temp_new,
            scenario=scen,
            rng=self.rng,
        )

        # 12. Commit state, advance progress / time
        s.tool_temp_c = tool_temp_new
        s.workpiece_temp_c = wp_temp_new
        s.tool_wear_mm = wear_new
        s.last_force_n = F_c
        s.last_power_w = P
        s.last_torque_n_mm = tau
        s.last_v_rms = v_rms_truth
        s.last_chatter_risk = risk
        s.last_roughness_mm = ra
        s.last_dimensional_error_mm = delta
        s.last_alarms = alarms

        s.progress_mm += a["feed_mm_per_min"] * self.dt / 60.0
        s.time_s += self.dt
        s.step += 1

        # Stash kinematics for the observation dict
        s_kinematics = {
            "cutting_speed_m_per_min": v_c,
            "feed_per_tooth_mm": f_z,
            "mrr_mm3_per_min": physics.material_removal_rate(radial, a["axial_depth_mm"], a["feed_mm_per_min"]),
        }
        self._kinematics_cache = s_kinematics

        # 13. Termination logic
        if alarms.any:
            s.terminated = True
            s.alarm_reason = alarms.reason
        if s.progress_mm >= scen.operation.length_mm:
            s.truncated = True  # operation completed normally
        if s.step >= scen.simulation.max_steps:
            s.truncated = True

    def _observe(self, *, zero_step: bool) -> tuple[dict[str, float], dict[str, Any]]:
        s = self._state
        scen = self.scenario
        if zero_step:
            kin = {
                "cutting_speed_m_per_min": 0.0,
                "feed_per_tooth_mm": 0.0,
                "mrr_mm3_per_min": 0.0,
            }
        else:
            kin = getattr(self, "_kinematics_cache", {
                "cutting_speed_m_per_min": 0.0,
                "feed_per_tooth_mm": 0.0,
                "mrr_mm3_per_min": 0.0,
            })

        truth_for_obs = {
            "force_n": s.last_force_n,
            "power_w": s.last_power_w,
            "vibration_rms": s.last_v_rms,
            "tool_temp_c": s.tool_temp_c,
            "workpiece_temp_c": s.workpiece_temp_c,
        }
        noisy = add_sensor_noise(truth_for_obs, scen.sensors, self.rng)

        obs: dict[str, float] = {
            "step": float(s.step),
            "time_s": s.time_s,
            "progress_mm": s.progress_mm,
            "spindle_rpm": float(s.last_action.get("spindle_rpm", 0.0)),
            "feed_mm_per_min": float(s.last_action.get("feed_mm_per_min", 0.0)),
            "axial_depth_mm": float(s.last_action.get("axial_depth_mm", 0.0)),
            "coolant": float(bool(s.last_action.get("coolant", False))),
            **{k: float(v) for k, v in kin.items()},
            "tool_wear_mm": s.tool_wear_mm,
            "chatter_risk": s.last_chatter_risk,
            "roughness_ra_mm": s.last_roughness_mm,
            "dimensional_error_mm": s.last_dimensional_error_mm,
            "torque_n_mm": s.last_torque_n_mm,
            **{f"obs_{k}": float(v) for k, v in noisy.items()},
            # also expose true sensor channels (without noise) for debugging
            **{k: float(v) for k, v in truth_for_obs.items()},
        }

        info = {
            "true_state": self.get_true_state(),
            "alarms": {
                "overload": s.last_alarms.overload,
                "breakage": s.last_alarms.breakage,
                "chatter": s.last_alarms.chatter,
                "thermal": s.last_alarms.thermal,
                "reason": s.alarm_reason,
            },
            "completed": (s.progress_mm >= scen.operation.length_mm) and not s.terminated,
        }
        return obs, info
