# Limitations of cnc-sim v1

This file is the explicit record of what this simulator **does not** model and which constants are placeholder rather than calibrated. It exists so that any downstream claim — "RL outperforms BO under simulator conditions X, Y, Z" — can be defended without overstating fidelity. Per the plan §8, every modeling decision should be reflected here.

## 0. The force channel is time-averaged Kienzle, not instantaneous

The `force_n` truth value is the Kienzle *average* resultant cutting force over a tool revolution — exactly $F_c = k_{c1.1} \cdot a_p \cdot h^{1-m_c} \cdot \phi(W)$, no per-tooth pulses. Two consequences a downstream agent must keep in mind:

1. The force channel as seen by the truth model has **no inherent variability**. Across a fixed-action run, `force_n` only changes when wear changes (slow). Rapid changes seen in practice — tooth-pass oscillations, entry/exit transients, runout, chip-thickness variation — are not modelled.
2. The variability in `obs_force_n` is therefore **purely sensor noise** (Gaussian draw from `sensors.force_noise_std`). An RL policy that learns to react to apparent force fluctuations is reacting to instrument noise, not to anything happening at the cutting edge.

The same applies, by construction, to `power_w` and `torque_n_mm`, which are derived from `force_n`. The vibration channel `vibration_rms` follows the same convention — deterministic in $(F_c, W)$ in the truth model, with noise added only on the observation channel (set `sensors.process_vibration_std > 0` to opt back into truth-state stochasticity if a study needs it).

This is a perfectly defensible modelling choice for a comparison-of-methods testbed; it is **not** defensible to claim that the simulator's force channel resembles a real force-sensor signal.

## 1. Physical effects not modeled

- **Regenerative chatter / stability lobes.** The simulator emits a phenomenological "chatter risk" indicator (`physics.critical_axial_depth`) that is a smooth bump in `n`-space, not a true stability lobe diagram. There is no time delay, no modal mass-stiffness-damping, no surface regeneration loop.
- **Spindle and servo dynamics.** Commanded `spindle_rpm` and `feed_mm_per_min` are applied instantaneously — no acceleration limit, no servo lag, no following error.
- **Tool runout, eccentricity, and individual-flute load variation.** All flutes are assumed identical; force is the average over a rotation.
- **Built-up edge (BUE), adhesive wear, and chip-thinning at low immersion.** These dominate Al 6061 in practice — see §3 below.
- **Residual stresses, work-hardening, and microstructural effects.**
- **Tool deflection beyond the linear `c_force * F_c` term in dimensional error.** No beam model, no FEM.
- **Workpiece deflection / fixture compliance.**
- **Coolant flow physics.** Coolant is a binary flag that scalar-multiplies the thermal drive (`1 - β · coolant`); there is no nozzle position, flow rate, or coolant exhaustion.
- **Spatial G-code interpretation.** "Operation progress" is a scalar `progress_mm` accumulated as `feed_mm_per_min · dt / 60`. There is no XYZ toolpath, no corner deceleration, no entry/exit transient.
- **Multiple operations.** Only slot milling at full radial engagement is supported in v1.
- **Multiple tools / tool changes within a run.** One tool, one wear state.
- **Acoustic emission, true frequency-domain vibration, modal participation.** `vibration_rms` is a scalar phenomenological proxy.

## 2. Constants taken from handbooks, not calibrated

Every numeric coefficient is a starting value pulled from a machining handbook or chosen to give plausible behaviour over the parameter envelope. None has been calibrated against experimental data on any real machine.

| Coefficient | Default | Source / rationale |
|---|---|---|
| `material.k_c11` (Al 6061) | 800 N/mm² | Sandvik / Tlusty handbook range for 6xxx aluminium |
| `material.m_c` | 0.25 | Kienzle exponent, Al alloys |
| `material.alpha_w` | 2.0 / mm | Phenomenological wear-amplification multiplier; not measured |
| `physics.thermal.tool_tau_seconds` | 8 s | Educated guess (small carbide insert in air with light coolant); not measured |
| `physics.thermal.tool_gain_k` | 0.18 K/W | Tuned so a ~840 W flooded nominal cut reaches steady state ≈ 85 °C; coolant-off long cuts can reach the alarm in tens of seconds |
| `physics.thermal.workpiece_tau_seconds` | 30 s | Larger thermal mass; arbitrary |
| `physics.thermal.workpiece_gain_k` | 0.04 K/W | Tuned so workpiece thermal channel does something at all under nominal cuts |
| `physics.thermal.coolant_beta` | 0.6 | "Coolant removes ~60% of cutting heat" — order-of-magnitude only |
| `physics.thermal.tool_max_c` | 250 °C | HSS-ish overheat threshold; tunable per scenario |
| `physics.wear.k_w` | 2.5e-11 | Measured at ~7.0 µm/min on `long_cut` at the nominal action — end-of-life flank wear (0.3 mm) reached in ~40 min of cutting. Picked so the wear → force → roughness coupling is meaningfully active over a 10–20 min run; not calibrated to any specific tool / material pair. |
| `physics.wear.a_exp`, `b_exp` | 3.0, 0.5 | Order-of-magnitude Taylor exponents |
| `physics.wear.t_ref_c` | 300 °C | Picked so `exp(T/T_ref)` is O(1) over the envelope |
| `physics.roughness.gamma_w`, `gamma_v` | 8, 2 | Tuned so worn-tool & vibrating cuts visibly degrade Ra |
| `physics.vibration.v0`, `c1`, `c2` | 0.05, 2e-4, 0.5 | Linear proxy fit to no published data |
| `physics.chatter.*` | see `scenarios/nominal.yaml` | Phenomenological — no real lobe diagram |
| `physics.dimensional.*` | see `scenarios/nominal.yaml` | Linear superposition; coefficients arbitrary |
| `tool.breakage_force_n`, `breakage_sharpness` | 4000 N, 0.005 | Sigmoid centred so breakage is rare in nominal cuts |

## 3. Material-specific caveats

- **Al 6061 wear is dominated by built-up edge.** The Taylor-style wear law in `physics.wear_rate` (with `v_c^a · f_z^b · exp(T/T_ref)`) is appropriate for *abrasive* wear regimes. For Al 6061, the correct dependence on cutting speed is non-monotone (low speed → BUE → high wear; high speed → suppressed BUE → lower wear). The simulator's wear model is therefore a *plausible* model for optimization research, not a faithful model of Al 6061 wear in particular.
- **`k_c11` for aluminium varies ~2× depending on alloy temper, tool coating, and flute geometry.** A different stock condition will not match the simulator quantitatively.

## 4. Sensor-model assumptions

- **Gaussian, white, channel-independent.** `sensors.add_sensor_noise` adds zero-mean Gaussian noise per channel from independent draws. Real CNC sensors typically have:
  - 1/f drift, especially on temperature
  - cross-channel correlation (vibration excites force-sensor structural modes)
  - non-zero bias (load cell offsets, thermocouple cold-junction error)
  - dropouts and saturation
- **Constant noise variance.** No SNR degradation under high signal levels.
- **No quantisation, no aliasing, no sample-and-hold artefacts.** All channels are sampled in lockstep at `dt`.

These are explicit anti-goals in plan §2.4 and would be added later if a research need (e.g., a robustness study) demands them.

## 5. Time-stepping assumptions

- **Forward Euler, fixed `dt`.** Default 50 ms. Stable for the time constants involved (tool thermal lag 8 s, workpiece 30 s) — `dt / τ ≪ 1`.
- **Not stiff-stable.** A user who shrinks one of the thermal `τ` values below `dt` will see the integrator overshoot. `physics.thermal_step` clamps the result at ambient to prevent unphysical undershoot, but accuracy is not guaranteed in that regime.
- **No sub-step interpolation.** Force is evaluated once per `dt` from the average chip thickness; no per-tooth force pulses.
- **No event-driven termination.** Alarms are evaluated at the end of each step; the run terminates *after* the offending step is fully recorded. The maximum power observable in a single step is therefore higher than `max_power_w` (see `tests/test_bounds.py` — the assert allows up to 2× P_max).

## 6. Validation status

The simulator has been verified for:

- **Internal consistency.** Same scenario + same seed → byte-identical CSV (`tests/test_determinism.py`).
- **Numerical boundedness.** No NaN/Inf across 1,000 random envelopes (`tests/test_bounds.py`).
- **Numerical stability.** No exceptions across 5,000 aggressive random rollouts (`tests/test_stability.py`).
- **Qualitative trend agreement.** Spearman ρ > 0.95 between each control input and its expected response over a 20-point sweep (`tests/test_monotonicity.py`).
- **Failure-mode coverage.** Each of overload / breakage / chatter / thermal alarms fires under a hand-crafted scenario (`tests/test_failure_modes.py`).
- **Optimization-problem structure.** Pareto front in (cycle time, tool life proxy, roughness, energy) is non-degenerate over a parameter grid (`tests/test_tradeoffs.py`).
- **File-format stability.** Scenarios and CSV/Parquet logs round-trip (`tests/test_roundtrip.py`).

The simulator has **not** been calibrated against:

- experimental cutting-force data from any specific machine, tool, or workpiece
- measured tool-wear curves
- measured workpiece surface profilometry
- real CNC sensor noise spectra

Any quantitative claim from the simulator should be interpreted in that light. Comparative claims ("RL recovers a better Pareto front than BO under noise level σ") are defensible because the comparison is internal to the testbed; absolute claims ("this scenario predicts a tool life of 12 minutes") are not.
