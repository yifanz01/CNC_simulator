"""Scenario schema, defaults, and YAML loading."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


# Sub-schemas -------------------------------------------------------------

class MachineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_spindle_rpm: float = Field(gt=0, default=18000.0)
    max_feed_mm_per_min: float = Field(gt=0, default=5000.0)
    max_axial_depth_mm: float = Field(gt=0, default=10.0)
    max_power_w: float = Field(gt=0, default=7500.0)
    efficiency: float = Field(gt=0.0, le=1.0, default=0.8)


class ToolSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diameter_mm: float = Field(gt=0, default=10.0)
    flutes: int = Field(gt=0, default=4)
    corner_radius_mm: float = Field(gt=0, default=0.5)
    initial_wear_mm: float = Field(ge=0, default=0.0)
    breakage_force_n: float = Field(gt=0, default=4000.0)
    breakage_sharpness: float = Field(gt=0, default=0.005)


class MaterialSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "AL6061"
    k_c11: float = Field(gt=0, default=800.0)
    m_c: float = Field(ge=0, lt=1, default=0.25)
    alpha_w: float = Field(ge=0, default=2.0)


class OperationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = "slot_milling"
    length_mm: float = Field(gt=0, default=100.0)
    ambient_c: float = Field(default=25.0)


class ActionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spindle_rpm: float = Field(ge=0, default=8000.0)
    feed_mm_per_min: float = Field(ge=0, default=1500.0)
    axial_depth_mm: float = Field(ge=0, default=2.0)
    coolant: bool = True


class SensorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force_noise_std: float = Field(ge=0, default=5.0)
    power_noise_std: float = Field(ge=0, default=50.0)
    vibration_noise_std: float = Field(ge=0, default=0.05)
    temperature_noise_std: float = Field(ge=0, default=1.0)
    # Truth-model vibration jitter. Default 0.0 keeps `vibration_rms` purely
    # deterministic in (F_c, W); all noise then lives in `obs_vibration_rms`.
    # Set > 0 to opt into the §3.7 stochastic-truth variant for studies that
    # need genuine process variability rather than just sensor noise.
    process_vibration_std: float = Field(ge=0, default=0.0)


class SimulationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dt_seconds: float = Field(gt=0, default=0.05)
    seed: int = 42
    max_steps: int = Field(gt=0, default=200_000)


class ThermalSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_tau_seconds: float = Field(gt=0, default=8.0)
    tool_gain_k: float = Field(ge=0, default=0.18)
    workpiece_tau_seconds: float = Field(gt=0, default=30.0)
    workpiece_gain_k: float = Field(ge=0, default=0.04)
    coolant_beta: float = Field(ge=0, le=1, default=0.6)
    tool_max_c: float = Field(gt=0, default=250.0)
    workpiece_max_c: float = Field(gt=0, default=120.0)


class WearSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k_w: float = Field(ge=0, default=2.5e-11)
    a_exp: float = Field(ge=0, default=3.0)
    b_exp: float = Field(ge=0, default=0.5)
    t_ref_c: float = Field(gt=0, default=300.0)


class RoughnessSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gamma_w: float = Field(ge=0, default=8.0)
    gamma_v: float = Field(ge=0, default=2.0)


class VibrationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    v0: float = Field(ge=0, default=0.05)
    c1: float = Field(ge=0, default=2.0e-4)
    c2: float = Field(ge=0, default=0.5)


class ChatterSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ap_crit_min: float = Field(gt=0, default=1.5)
    ap_crit_max: float = Field(gt=0, default=8.0)
    fz_ref: float = Field(gt=0, default=0.08)
    w1: float = Field(ge=0, default=1.0)
    w2: float = Field(ge=0, default=0.4)
    w3: float = Field(ge=0, default=0.5)
    threshold: float = Field(gt=0, default=1.5)


class DimensionalSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    c_force: float = Field(default=2.0e-5)
    c_thermal: float = Field(default=1.5e-4)
    c_wear: float = Field(default=2.0e-2)


class PhysicsSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thermal: ThermalSpec = ThermalSpec()
    wear: WearSpec = WearSpec()
    roughness: RoughnessSpec = RoughnessSpec()
    vibration: VibrationSpec = VibrationSpec()
    chatter: ChatterSpec = ChatterSpec()
    dimensional: DimensionalSpec = DimensionalSpec()


# Top-level scenario ------------------------------------------------------

class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    machine: MachineSpec = MachineSpec()
    tool: ToolSpec = ToolSpec()
    material: MaterialSpec = MaterialSpec()
    operation: OperationSpec = OperationSpec()
    initial_action: ActionSpec = ActionSpec()
    sensors: SensorSpec = SensorSpec()
    simulation: SimulationSpec = SimulationSpec()
    physics: PhysicsSpec = PhysicsSpec()

    @model_validator(mode="after")
    def _check_action_within_machine_limits(self) -> "Scenario":
        a = self.initial_action
        m = self.machine
        if a.spindle_rpm > m.max_spindle_rpm:
            raise ValueError("initial_action.spindle_rpm exceeds machine.max_spindle_rpm")
        if a.feed_mm_per_min > m.max_feed_mm_per_min:
            raise ValueError("initial_action.feed_mm_per_min exceeds machine.max_feed_mm_per_min")
        if a.axial_depth_mm > m.max_axial_depth_mm:
            raise ValueError("initial_action.axial_depth_mm exceeds machine.max_axial_depth_mm")
        return self


# YAML loading ------------------------------------------------------------

def load_scenario(path: str | Path) -> Scenario:
    """Load + validate a YAML scenario. Raises pydantic ValidationError on bad data."""
    path = Path(path)
    with path.open("r") as f:
        raw = yaml.safe_load(f) or {}
    return Scenario.model_validate(raw)


def dump_scenario(scenario: Scenario, path: str | Path) -> None:
    """Write a Scenario back to YAML (used for round-trip tests)."""
    path = Path(path)
    with path.open("w") as f:
        yaml.safe_dump(scenario.model_dump(mode="json"), f, sort_keys=False)
