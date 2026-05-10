"""Gymnasium-compatible wrapper around CNCMillingEnv with a default reward."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from cnc_sim.env import CNCMillingEnv
from cnc_sim.scenario import Scenario, load_scenario


# Order of channels in the flat observation vector.
OBS_KEYS: tuple[str, ...] = (
    "progress_mm",
    "spindle_rpm",
    "feed_mm_per_min",
    "axial_depth_mm",
    "coolant",
    "cutting_speed_m_per_min",
    "feed_per_tooth_mm",
    "mrr_mm3_per_min",
    "obs_force_n",
    "obs_power_w",
    "obs_vibration_rms",
    "obs_tool_temp_c",
    "obs_workpiece_temp_c",
    "tool_wear_mm",
    "chatter_risk",
    "roughness_ra_mm",
    "dimensional_error_mm",
)


class CNCMillingGymEnv(gym.Env):
    """Gymnasium API: action = [rpm, feed, depth, coolant_prob], obs = float32 vector.

    Reward (per step): -(w_t * dt + w_e * P*dt + w_r * Ra*1e3) with large penalty
    on alarm and a small bonus on successful completion. Tweak via constructor
    or subclass.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        scenario: Scenario | str | Path,
        seed: int | None = None,
        reward_weights: dict[str, float] | None = None,
        alarm_penalty: float = 100.0,
        completion_bonus: float = 10.0,
    ) -> None:
        super().__init__()
        if not isinstance(scenario, Scenario):
            scenario = load_scenario(scenario)
        self.scenario = scenario
        self.env = CNCMillingEnv(scenario, seed=seed)

        m = scenario.machine
        self.action_space = gym.spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array(
                [m.max_spindle_rpm, m.max_feed_mm_per_min, m.max_axial_depth_mm, 1.0],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(OBS_KEYS),),
            dtype=np.float32,
        )

        self.reward_weights = {
            "time_s": 1.0,
            "energy_kj": 0.05,
            "roughness_um": 0.5,
        }
        if reward_weights:
            self.reward_weights.update(reward_weights)
        self.alarm_penalty = float(alarm_penalty)
        self.completion_bonus = float(completion_bonus)

    # Gym API ------------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs_dict, info = self.env.reset(seed=seed)
        return self._flatten(obs_dict), info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        a = self._action_from_array(action)
        obs_dict, terminated, truncated, info = self.env.step(a)
        reward = self._compute_reward(obs_dict, info, terminated, truncated)
        return self._flatten(obs_dict), reward, terminated, truncated, info

    def render(self) -> None:
        self.env.render()

    def close(self) -> None:
        self.env.close()

    # Helpers ------------------------------------------------------------

    def _action_from_array(self, action: np.ndarray) -> dict[str, Any]:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.shape[0] < 4:
            raise ValueError(f"action vector must have 4 elements, got {a.shape[0]}")
        return {
            "spindle_rpm": float(a[0]),
            "feed_mm_per_min": float(a[1]),
            "axial_depth_mm": float(a[2]),
            "coolant": bool(a[3] >= 0.5),
        }

    def _flatten(self, obs_dict: dict[str, float]) -> np.ndarray:
        return np.asarray(
            [float(obs_dict.get(k, 0.0)) for k in OBS_KEYS],
            dtype=np.float32,
        )

    def _compute_reward(
        self,
        obs: dict[str, float],
        info: dict[str, Any],
        terminated: bool,
        truncated: bool,
    ) -> float:
        dt = self.env.dt
        P = float(obs.get("obs_power_w", 0.0))
        Ra = float(obs.get("roughness_ra_mm", 0.0))
        w = self.reward_weights
        reward = -(
            w["time_s"] * dt
            + w["energy_kj"] * (P * dt / 1000.0)
            + w["roughness_um"] * (Ra * 1000.0)
        )
        if terminated and info.get("alarms", {}).get("reason"):
            reward -= self.alarm_penalty
        if truncated and info.get("completed", False):
            reward += self.completion_bonus
        return float(reward)


# Registration so `gymnasium.make("CNCMilling-v0", scenario=...)` works.
_REGISTERED = False


def register_default(scenario_path: str | Path | None = None) -> None:
    """Register the env with Gymnasium. Idempotent."""
    global _REGISTERED
    if _REGISTERED:
        return
    if scenario_path is None:
        scenario_path = Path(__file__).resolve().parent.parent / "scenarios" / "nominal.yaml"
    gym.register(
        id="CNCMilling-v0",
        entry_point="cnc_sim.gym_wrapper:CNCMillingGymEnv",
        kwargs={"scenario": str(scenario_path)},
    )
    _REGISTERED = True


# Auto-register on import so `gym.make("CNCMilling-v0")` Just Works in tests
# and example scripts. No-op if already registered.
register_default()
