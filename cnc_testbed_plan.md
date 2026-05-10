# Plan: A Reliable CNC Process Simulation Testbed for Optimization Research

**Purpose of this document.** This is an executable plan for building a small, reliable, controllable CNC process simulator in Python. The simulator is **not** the research contribution. It is a *testbed* on which the actual research — process-optimization methods such as RL agents, knowledge-graph-driven search, Bayesian optimization, etc. — will run. The plan is sized so that the testbed is finished in roughly two months and then gets out of the way.

---

## 1. Framing

### 1.1 What this testbed is

A Python simulator of a single CNC milling operation that:

- Accepts controllable inputs (feed rate, spindle speed, depth of cut, etc.).
- Produces realistic-looking process signals (force, power, temperature, tool wear, roughness, dimensional error, alarms).
- Runs deterministically given a scenario file and random seed.
- Exposes a Gym-compatible interface so optimization methods can plug in directly.

### 1.2 What this testbed is **not**

- It is not a calibrated digital twin of any specific real CNC machine.
- It is not a finite-element or chatter-stability simulator.
- It is not a CAM tool or G-code parser.
- It is not a research contribution in itself.

### 1.3 Definition of "reliable"

For a research testbed, "reliable" has a narrow, achievable meaning. It means:

1. **Internally consistent** — same scenario + same seed → byte-identical output.
2. **Physically plausible trends** — directions of effect match textbook physics (more feed → more force, more wear → more roughness, etc.).
3. **Numerically bounded** — outputs stay in documented physical ranges across the entire parameter envelope.
4. **Numerically stable** — no NaNs, no exceptions, no silent failures, even under aggressive automated parameter exploration (this is what RL agents will produce).
5. **Has the right optimization structure** — meaningful trade-offs (productivity vs. quality vs. tool life), with constraints that bite. No single setting dominates.

If all five hold, the testbed is reliable enough for the research. Anything beyond that is over-engineering.

### 1.4 Anti-goals (explicit non-goals)

- Calibration against any specific real machine or material.
- Quantitative agreement with experimental cutting-force or wear data.
- Coverage of multiple operations, multiple materials, multiple machines in v1.
- High-fidelity chatter or thermal physics.
- Visualization beyond simple plots from saved logs.

---

## 2. Scope of v1

### 2.1 The single configuration

| Item | Choice |
|---|---|
| Machine | Generic 3-axis vertical milling machine |
| Operation | Slot milling (full radial engagement) |
| Tool | Flat end mill, configurable diameter and flute count |
| Material | Aluminum 6061 (single material; constants from a machining handbook) |
| Stock | Rectangular block of configurable length |

> **Note on material choice.** Al 6061 is convenient (low forces, standard handbook constants), but its tool-wear behavior is dominated by built-up edge, not abrasion. The Taylor-style wear model in this testbed is therefore a *plausible* model for optimization research, not a faithful model of Al 6061 wear. This is documented in the limitations file.

### 2.2 Controllable inputs (what the optimizer touches)

| Input | Symbol | Unit | Typical range |
|---|---|---|---|
| Spindle speed | n | rpm | 1,000–18,000 |
| Feed rate | F | mm/min | 100–4,000 |
| Axial depth of cut | $a_p$ | mm | 0.1–10 |
| Radial engagement | $a_e$ | mm | (= tool diameter for full slot) |
| Coolant on/off | — | bool | {0, 1} |

### 2.3 Outputs (state and observations)

True state, logged at every time step:

- Time, toolpath progress
- Feed per tooth, cutting speed, material removal rate
- Cutting force (resultant), spindle torque, spindle power
- Tool temperature, workpiece temperature
- Tool wear (flank wear width)
- Vibration RMS (proxy), chatter risk indicator
- Surface roughness (running estimate), dimensional error (running estimate)
- Alarm flags: overload, breakage, chatter, thermal

Observations = true state + Gaussian noise (per channel) + optional bias/drift.

### 2.4 In v1 / out of v1

| In v1 | Out of v1 (parking lot) |
|---|---|
| One operation, one tool, one material | Multiple operations, multiple materials |
| Kienzle force, Taylor wear, lumped thermal | Mechanistic shear-zone model, FE thermal |
| Chatter as a dimensionless indicator | Stability lobes, regenerative dynamics |
| Gaussian sensor noise | Drift, dropouts, bias, sensor failure |
| Overload / breakage / chatter alarms | Coolant failure, fixture looseness, machine drift |
| Slot path as cumulative length | Spatial G-code interpretation |
| CSV/Parquet logs + matplotlib plots | 3D visualization, dashboards, replay UI |
| Gymnasium wrapper | REST/WebSocket APIs, multi-agent wrappers |

Anything in the right column can be added later if a research need arises. Do not add it preemptively.

---

## 3. Physics models (concrete equations)

The whole physics layer should fit in one file (`physics.py`), under ~400 lines.

### 3.1 Kinematic quantities

Cutting speed:
$$v_c = \frac{\pi \cdot D \cdot n}{1000} \quad \text{[m/min]}$$

Feed per tooth:
$$f_z = \frac{F}{n \cdot z} \quad \text{[mm/tooth]}$$

Material removal rate:
$$Q = a_e \cdot a_p \cdot F \quad \text{[mm}^3\text{/min]}$$

### 3.2 Cutting force (Kienzle)

Average resultant cutting force:
$$F_c = k_{c1.1} \cdot b \cdot h^{1 - m_c} \cdot \phi(W)$$

where:
- $b = a_p$ (chip width, mm)
- $h = f_z \cdot \sin(\kappa)$, with $\kappa = 90°$ for flat end mill (so $h = f_z$)
- $k_{c1.1}$, $m_c$ are material constants (Kienzle parameters)
- $\phi(W) = 1 + \alpha_W \cdot W$ is a wear-amplification factor (W = flank wear)

Handbook starting values for Al 6061:
- $k_{c1.1} \approx 800$ N/mm²
- $m_c \approx 0.25$
- $\alpha_W \approx 2.0$ /mm (tunable)

These are starting numbers, not validated. Document them as such.

### 3.3 Power and torque

$$P = \frac{F_c \cdot v_c}{60 \cdot \eta} \quad \text{[W]}$$

with machine efficiency $\eta \approx 0.8$. Torque: $\tau = F_c \cdot D/2$.

### 3.4 Temperature (first-order thermal lag)

$$\tau_T \frac{dT}{dt} + (T - T_\infty) = K_T \cdot P \cdot (1 - \beta \cdot \text{coolant})$$

Two parameters per surface (tool, workpiece): time constant $\tau_T$ and gain $K_T$. Coolant reduces effective heat input by factor $\beta \in [0, 1]$.

### 3.5 Tool wear (extended Taylor, integrated)

$$\frac{dW}{dt} = K_W \cdot v_c^a \cdot f_z^b \cdot \exp\left(\frac{T_{\text{tool}}}{T_{\text{ref}}}\right)$$

with handbook exponents (e.g., $a \approx 3$, $b \approx 0.5$) and a thermal acceleration term. $W$ is monotonically non-decreasing. Integrate using the same time step as the simulation loop.

### 3.6 Surface roughness (theoretical + degradation)

Theoretical roughness from feed marks:
$$R_{a,\text{theory}} = \frac{f_z^2}{32 \cdot r_c}$$

with $r_c$ as effective corner radius. Apply a degradation multiplier:
$$R_a = R_{a,\text{theory}} \cdot (1 + \gamma_W \cdot W) \cdot (1 + \gamma_V \cdot V_{\text{rms}})$$

### 3.7 Vibration RMS (proxy, no dynamics)

$$V_{\text{rms}} = V_0 + c_1 \cdot F_c + c_2 \cdot W + \text{Gauss}(0, \sigma_V)$$

This is explicitly a phenomenological proxy. The plan does **not** model regenerative dynamics. Document this clearly.

### 3.8 Chatter risk indicator

$$\text{risk} = w_1 \cdot \frac{a_p}{a_{p,\text{crit}}(n)} + w_2 \cdot \frac{f_z}{f_{z,\text{ref}}} + w_3 \cdot W$$

with $a_{p,\text{crit}}(n)$ a simple piecewise function of spindle speed (no real stability lobe; just plausible regions). When risk crosses threshold → chatter alarm.

### 3.9 Dimensional error

$$\Delta = c_F \cdot F_c + c_T \cdot (T_{\text{wp}} - T_\infty) + c_W \cdot W$$

A simple linear combination of force-induced deflection, thermal expansion, and wear-induced offset. All coefficients are tunable.

### 3.10 Alarms (hard limits)

- **Overload**: $P > P_{\max}$
- **Breakage** (probabilistic): $P_{\text{break}} = \sigma\bigl(k \cdot (F_c - F_{c,\text{break}})\bigr)$, sampled per step
- **Chatter**: risk indicator exceeds threshold
- **Thermal**: $T > T_{\max}$

When an alarm fires, the run terminates with a labeled failure reason.

---

## 4. Architecture

### 4.1 File layout

```
cnc_sim/
├── README.md
├── pyproject.toml
├── cnc_sim/
│   ├── __init__.py
│   ├── physics.py           # all equations from Section 3
│   ├── env.py               # CNCMillingEnv: reset, step, state
│   ├── sensors.py           # Gaussian noise + optional bias/drift
│   ├── scenario.py          # YAML schema, loading, validation
│   ├── logger.py            # time-series + summary, CSV + Parquet
│   ├── alarms.py            # overload/breakage/chatter/thermal logic
│   └── gym_wrapper.py       # Gymnasium-compatible adapter
├── scenarios/
│   ├── nominal.yaml
│   ├── aggressive_feed.yaml
│   └── worn_tool.yaml
├── tests/
│   ├── test_determinism.py
│   ├── test_bounds.py
│   ├── test_monotonicity.py
│   ├── test_stability.py
│   ├── test_failure_modes.py
│   ├── test_tradeoffs.py
│   └── test_roundtrip.py
├── examples/
│   └── run_one_scenario.py
└── docs/
    └── limitations.md
```

This is the entire codebase. Resist adding modules.

### 4.2 The core interface (`env.py`)

```python
class CNCMillingEnv:
    def __init__(self, scenario: dict, seed: int): ...
    def reset(self) -> dict: ...                  # returns observation
    def step(self, action: dict) -> tuple:        # action -> (obs, reward, done, info)
        ...
    def get_true_state(self) -> dict: ...         # for debugging/logging only
    def render(self) -> None: ...                 # matplotlib snapshot
    def close(self) -> None: ...
```

The `action` dict contains the controllable inputs from §2.2. The `info` dict contains true state + alarms. Reward is left to the wrapper — the env is reward-agnostic.

### 4.3 Time stepping

Fixed time step $\Delta t$ (default 50 ms). All differential equations use forward Euler — sufficient for the time constants involved. The simulator loop:

1. Receive action (control inputs).
2. Clip to machine limits.
3. Update kinematics.
4. Update force, power.
5. Integrate temperature, wear.
6. Update roughness, dimensional error, vibration RMS.
7. Evaluate alarms.
8. Apply sensor noise.
9. Emit observation, log row, advance progress.

### 4.4 Scenario file format (YAML)

```yaml
machine:
  max_spindle_rpm: 18000
  max_feed_mm_per_min: 5000
  max_power_w: 7500
tool:
  diameter_mm: 10.0
  flutes: 4
  initial_wear_mm: 0.0
material:
  name: "AL6061"
  k_c11: 800
  m_c: 0.25
operation:
  type: "slot_milling"
  length_mm: 100
  axial_depth_mm: 2.0
initial_action:
  spindle_rpm: 8000
  feed_mm_per_min: 1500
  axial_depth_mm: 2.0
  coolant: 1
sensors:
  force_noise_std: 5.0
  power_noise_std: 50.0
  vibration_noise_std: 0.05
  temperature_noise_std: 1.0
simulation:
  dt_seconds: 0.05
  seed: 42
```

Validate on load (use `pydantic` or hand-rolled checks). Reject malformed scenarios with clear errors.

---

## 5. Implementation phases (week-by-week)

### Week 1: Physics module + unit tests

- Implement all equations from §3 in `physics.py` as pure functions.
- Each equation gets a unit test for: known inputs → expected outputs at handbook conditions; monotonicity in each argument; output non-negative where appropriate.
- No I/O, no environment class, no scenario logic yet.
- **Exit criterion**: `pytest tests/test_physics.py` passes.

### Week 2: Environment skeleton + scenarios

- Implement `CNCMillingEnv` with reset/step/get_true_state.
- Implement scenario loading and validation.
- Wire physics into the time-stepping loop.
- Write `nominal.yaml` and run one full simulation end-to-end. Output goes to stdout for now.
- **Exit criterion**: `python examples/run_one_scenario.py` runs to completion and prints final summary.

### Week 3: Logging + reproducibility

- Implement CSV time-series logger and Parquet option.
- Implement run summary (final values, alarms, max/min stats).
- Lock down all RNG to a single seeded generator passed through the env.
- **Exit criterion**: same scenario + same seed run twice produces byte-identical CSVs.

### Week 4: Sensor layer + alarms

- Implement Gaussian noise per output channel.
- Implement overload, breakage, chatter, thermal alarms.
- Write 2–3 additional scenarios that should trigger alarms.
- **Exit criterion**: alarm scenarios reliably terminate with the expected failure reason; healthy scenarios complete without alarms.

### Week 5: Gym wrapper + reward hook

- Implement `gym_wrapper.py` with the standard Gymnasium API.
- Provide a default reward function (e.g., negative of weighted sum of cycle time + energy + roughness, with large penalties on alarms).
- Run a random-policy rollout end-to-end. Run a tabular Q-learning toy agent for 10–100 episodes just to confirm the loop works.
- **Exit criterion**: `gymnasium.make("CNCMilling-v0")` works; random and toy agents run without errors.

### Weeks 6–7: Reliability test suite

This is the gate to "v1 done." See §6.

### Week 8: Documentation + limitations file + tag v1

- Write `README.md` with quickstart, API reference, scenario format.
- Finalize `docs/limitations.md` (see §8).
- Tag v1.0.0 in git.
- **Exit criterion**: a colleague who has not seen the code can clone, install, and run a scenario in under 15 minutes.

After Week 8, the simulator is frozen for the duration of the optimization research. Only fix bugs; do not add features.

---

## 6. The seven-test reliability suite

This is the most important section. Each test is automated and runs on every commit. **Passing all seven is the definition of "reliable" for this project.**

### Test 1: Determinism

```python
def test_determinism():
    env1 = CNCMillingEnv(scenario, seed=42)
    env2 = CNCMillingEnv(scenario, seed=42)
    log1 = run_to_completion(env1, fixed_action_sequence)
    log2 = run_to_completion(env2, fixed_action_sequence)
    assert log1.equals(log2)  # exact equality on every column
```

Run for at least three different scenarios.

### Test 2: Bounds

For 1,000 random scenarios drawn from the full parameter envelope:

- Force ≥ 0 always
- Power ∈ [0, P_max × 1.5] (allows overload region but not absurd values)
- Temperature ∈ [ambient, T_max × 1.2]
- Wear monotonically non-decreasing
- Roughness ≥ theoretical-roughness floor
- All values finite (no NaN, no Inf)

### Test 3: Monotonicity

For each pair below, run a sweep with all other inputs fixed; confirm sign of effect:

| Vary | Should increase | Should decrease |
|---|---|---|
| Feed rate | Force, roughness, MRR | (cycle time) |
| Spindle speed | Cutting speed, temperature, wear rate | Feed per tooth |
| Axial depth | Force, power, MRR | — |
| Tool wear | Force, roughness | — |
| Coolant on | — | Temperature |

Each direction tested with a Spearman rank correlation > 0.95 over a 20-point sweep.

### Test 4: Stability under stress

Sample 5,000 random parameter combinations, including extreme corners (max feed + max depth + worn tool, etc.). For each:

- Simulator runs without throwing.
- All outputs finite.
- Run terminates either by completion or by an expected alarm.

This is the test that catches what an RL agent will eventually find.

### Test 5: Failure modes

For each alarm type, hand-craft a scenario that should trigger it:

- Push depth + feed → overload alarm.
- Push force beyond breakage threshold → breakage alarm.
- Push high $a_p$ at low $n$ → chatter alarm.
- Disable coolant + high cutting speed for long duration → thermal alarm.

Confirm correct alarm fires within the expected time window. Confirm benign scenarios do not trigger any alarm in 100 random seeds.

### Test 6: Trade-off structure

Run a grid sweep over (feed, spindle speed, depth) and confirm the Pareto front in (cycle time, tool life, surface roughness, energy) is non-degenerate:

- No single configuration dominates all others.
- The Pareto front contains ≥ 5% of grid points (it is not a single corner).
- Increasing any one parameter without limit eventually triggers an alarm.

If the Pareto front collapses to one point, the optimization problem is trivial and the testbed needs retuning.

### Test 7: Round-trip

Save a scenario → load it → run → save the resulting log → reload the log → confirm the run can be reconstructed (or replayed, if replay is implemented). This guarantees the file formats are stable.

---

## 7. What "v1 done" means

The simulator is complete when **every one of the following is true**:

- All seven reliability tests pass on the CI runner (or local equivalent).
- The README has a working quickstart.
- The Gym wrapper runs with a random agent and a toy Q-learning agent without errors.
- At least four scenarios exist: nominal, aggressive feed, worn tool, coolant failure.
- `docs/limitations.md` exists and is honest.
- Git tag `v1.0.0` is created.

Once these are true, **stop working on the simulator**. Move to the actual research.

---

## 8. The living limitations file (`docs/limitations.md`)

Start writing this on day one. It exists to protect the thesis at defense. Required sections:

1. **Physical effects not modeled** (regenerative chatter, residual stresses, tool runout, spindle dynamics, servo lag, …).
2. **Constants taken from handbooks rather than calibrated** (every $k$, $m$, $\alpha$, $\tau$).
3. **Material-specific caveats** (Al 6061 wear is BUE-dominated; the Taylor model used here is generic, not faithful).
4. **Sensor-model assumptions** (Gaussian, white, channel-independent — real CNC noise is none of these).
5. **Time-stepping assumptions** (forward Euler, fixed dt; not stiff-stable).
6. **Validation status** — explicitly: "the simulator has been verified for internal consistency and qualitative trend agreement with textbook physics; it has **not** been calibrated against experimental data."

Update this file every time a modeling decision is made. It is the document that makes the eventual claim "RL outperforms BO under simulator conditions X, Y, Z" defensible.

---

## 9. Risks specific to this plan

| Risk | Mitigation |
|---|---|
| Scope creep — "just add chatter physics" | Parking lot in §2.4; only add if a research need forces it |
| Over-tuning the physics to look "realistic" | Reliability tests, not realism, are the bar |
| RL agent finds NaN-producing corner | Test 4 catches this before research starts |
| Optimizer finds a degenerate optimum | Test 6 catches this; retune coefficients if Pareto collapses |
| Reviewer asks "why should we believe these numbers" | The limitations file plus the framing as a *testbed for comparing methods* |
| Two months becomes six | Strip more from §2.4; the timeline is the constraint, not the feature set |

---

## 10. After v1: how this gets used in the research

The simulator is the *instrument*. The PhD findings come from running optimization methods on it and comparing them. A reasonable shape for the rest of the research:

- **Study A**: comparison of RL (PPO, SAC), Bayesian optimization, evolutionary search on the same scenario suite. What works under sparse rewards, dense rewards, hard constraints, sensor noise?
- **Study B**: knowledge-graph-driven warm-starting of optimizers. Does a KG of process knowledge accelerate convergence vs. tabula-rasa methods?
- **Study C**: robustness — how do learned policies degrade when sensor noise increases, when material constants drift, when an unexpected alarm scenario appears?

These are the actual contributions. The simulator just needs to not be the bottleneck.

---

## 11. References (starting points, not exhaustive)

- Altintas, Y. *Manufacturing Automation: Metal Cutting Mechanics, Machine Tool Vibrations, and CNC Design*, 2nd ed., Cambridge University Press, 2012. — canonical reference for milling mechanics.
- Kienzle, O. "Die Bestimmung von Kräften und Leistungen an spanenden Werkzeugen und Werkzeugmaschinen." *VDI-Z* 94 (1952). — Kienzle force model.
- Taylor, F. W. *On the Art of Cutting Metals*, 1907. — original tool-life equation.
- Tlusty, J. *Manufacturing Processes and Equipment*, Prentice Hall, 1999. — practical machining handbook with constants.
- Sandvik Coromant *Technical Guide* (online) — accessible source of material constants for milling.
- Towara et al., *PHM 2010 Tool Wear Challenge dataset* — useful later if calibration becomes desired.

---

## 12. Immediate next action

Create the project skeleton (Section 4.1), set up `pyproject.toml`, install dependencies (`numpy`, `pandas`, `pyyaml`, `gymnasium`, `pytest`), and write the first two unit tests for the Kienzle force equation. Do this in one sitting. The rest of Week 1 follows from there.
