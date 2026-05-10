"""Alarm evaluation: overload, breakage, chatter, thermal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cnc_sim import physics
from cnc_sim.scenario import Scenario


@dataclass(frozen=True)
class AlarmReport:
    overload: bool = False
    breakage: bool = False
    chatter: bool = False
    thermal: bool = False

    @property
    def any(self) -> bool:
        return self.overload or self.breakage or self.chatter or self.thermal

    @property
    def reason(self) -> str | None:
        if self.overload:
            return "overload"
        if self.breakage:
            return "breakage"
        if self.chatter:
            return "chatter"
        if self.thermal:
            return "thermal"
        return None


def evaluate_alarms(
    *,
    power_w: float,
    force_n: float,
    chatter_risk: float,
    tool_temp_c: float,
    workpiece_temp_c: float,
    scenario: Scenario,
    rng: np.random.Generator,
) -> AlarmReport:
    overload = power_w > scenario.machine.max_power_w

    p_break = physics.breakage_probability(
        force_n=force_n,
        force_break_n=scenario.tool.breakage_force_n,
        sharpness=scenario.tool.breakage_sharpness,
    )
    breakage = bool(rng.random() < p_break)

    chatter = chatter_risk > scenario.physics.chatter.threshold

    thermal = (
        tool_temp_c > scenario.physics.thermal.tool_max_c
        or workpiece_temp_c > scenario.physics.thermal.workpiece_max_c
    )

    return AlarmReport(
        overload=overload,
        breakage=breakage,
        chatter=chatter,
        thermal=thermal,
    )
