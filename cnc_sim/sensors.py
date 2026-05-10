"""Per-channel Gaussian sensor noise applied to the true state.

Channel-independent, white, zero-mean. Limitations file documents that real
CNC sensor noise is none of these.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from cnc_sim.scenario import SensorSpec


_NOISE_MAP: dict[str, str] = {
    "force_n": "force_noise_std",
    "power_w": "power_noise_std",
    "vibration_rms": "vibration_noise_std",
    "tool_temp_c": "temperature_noise_std",
    "workpiece_temp_c": "temperature_noise_std",
}


def add_sensor_noise(
    true_state: Mapping[str, float],
    spec: SensorSpec,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Return a copy of true_state with Gaussian noise added on observable channels."""
    noisy: dict[str, float] = dict(true_state)
    for channel, std_attr in _NOISE_MAP.items():
        if channel not in noisy:
            continue
        std = float(getattr(spec, std_attr))
        if std <= 0.0:
            continue
        noisy[channel] = float(noisy[channel]) + float(rng.normal(0.0, std))
    return noisy
