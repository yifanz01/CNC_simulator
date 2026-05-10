# cnc-sim

**What is this?** A small Python simulator of a single CNC milling operation. Given control inputs (spindle rpm, feed rate, axial depth, coolant on/off) it produces deterministic time-series of force, power, temperature, tool wear, surface roughness, dimensional error, and four alarm channels (overload / breakage / chatter / thermal). Roughly 50 ms per simulated tick at the default `dt`; same seed → byte-identical output.

**What is it for?** Comparing process-optimization methods — RL (PPO, SAC), Bayesian optimization, evolutionary search, knowledge-graph-driven warm starts — on a controlled, repeatable testbed, with a Gymnasium-compatible interface (`gym.make("CNCMilling-v0")`). The core env is reward-agnostic; the default reward lives in the wrapper and is easy to override.

**What is it *not* for?** Predicting cutting forces on any specific real machine. Nothing here is calibrated against experimental data — every coefficient is a handbook starting value, tuned to give a meaningful trade-off landscape, not to match reality. The simulator does not model regenerative chatter, FE thermal physics, multi-operation toolpaths, sensor drift, or anything else listed in [`docs/limitations.md`](docs/limitations.md). Comparative claims ("RL recovers a better Pareto front than BO under noise level σ") are defensible because the comparison is internal to the testbed; absolute claims ("predicted tool life on this insert is 12 minutes") are not.

See [`cnc_testbed_plan.md`](cnc_testbed_plan.md) for the full design rationale and [`docs/test_report.md`](docs/test_report.md) for the verification status.

## Install

```bash
uv sync --extra dev
```

Python 3.11+ is required; `uv` manages the venv automatically.

## Quickstart

```bash
uv run python examples/run_one_scenario.py scenarios/nominal.yaml
```

This loads a scenario, runs it to completion, writes a CSV time-series to `logs/nominal.csv`, and prints a summary.

```python
from cnc_sim import CNCMillingEnv, load_scenario

scenario = load_scenario("scenarios/nominal.yaml")
env = CNCMillingEnv(scenario, seed=42)
obs, info = env.reset()

for _ in range(200):
    obs, terminated, truncated, info = env.step({
        "spindle_rpm": 8000,
        "feed_mm_per_min": 1500,
        "axial_depth_mm": 2.0,
        "coolant": True,
    })
    if terminated or truncated:
        break

print(env.get_true_state())
```

The Gymnasium wrapper:

```python
import gymnasium as gym
import cnc_sim.gym_wrapper  # registers "CNCMilling-v0"

env = gym.make("CNCMilling-v0")
obs, info = env.reset(seed=0)
for _ in range(200):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

The Gym action vector is `[spindle_rpm, feed_mm_per_min, axial_depth_mm, coolant_prob]`. Coolant is on when `coolant_prob >= 0.5`. The default reward is `-(w_t · dt + w_e · P·dt + w_r · Ra)` per step, with a large penalty on alarm and a small bonus on completion. Override via `CNCMillingGymEnv(... reward_weights=...)`.

## Scenario file format

Scenarios are YAML with eight top-level sections, validated by `pydantic`. See `scenarios/nominal.yaml` for the canonical example.

| Section | Purpose |
|---|---|
| `machine` | Spindle/feed/depth/power limits, drivetrain efficiency |
| `tool` | Diameter, flute count, corner radius, initial wear, breakage threshold |
| `material` | Kienzle constants `k_c1.1`, `m_c`, wear-amplification `α_W` |
| `operation` | Slot length, ambient temperature |
| `initial_action` | Default control inputs for `step(None)` |
| `sensors` | Per-channel Gaussian noise std + truth-model vibration jitter |
| `simulation` | `dt_seconds`, `seed`, `max_steps` |
| `physics` | Thermal, wear, roughness, vibration, chatter, dimensional sub-blocks |

All numeric fields have sensible defaults; `extra="forbid"` so typos error out.

Round-trip with:

```python
from cnc_sim import dump_scenario, load_scenario
s = load_scenario("scenarios/nominal.yaml")
dump_scenario(s, "/tmp/round.yaml")
assert load_scenario("/tmp/round.yaml").model_dump() == s.model_dump()
```

## API reference

`cnc_sim.CNCMillingEnv(scenario, seed=None)`

| Method | Returns |
|---|---|
| `reset(seed=None)` | `(obs: dict, info: dict)` |
| `step(action: dict \| None)` | `(obs: dict, terminated: bool, truncated: bool, info: dict)` |
| `get_true_state()` | full internal state, for debug/logging |
| `render()` | one-line text snapshot |
| `close()` | no-op |

The action dict accepts `spindle_rpm`, `feed_mm_per_min`, `axial_depth_mm`, `coolant`. Missing keys keep their previous value. Pass `None` to repeat the last action. All inputs are clipped to machine limits.

`obs` keys (per step):
`step, time_s, progress_mm, spindle_rpm, feed_mm_per_min, axial_depth_mm, coolant, cutting_speed_m_per_min, feed_per_tooth_mm, mrr_mm3_per_min, force_n, power_w, tool_temp_c, workpiece_temp_c, tool_wear_mm, vibration_rms, chatter_risk, roughness_ra_mm, dimensional_error_mm, torque_n_mm` — plus `obs_force_n / obs_power_w / obs_vibration_rms / obs_tool_temp_c / obs_workpiece_temp_c` (sensor-noised versions of the same channels).

`info` carries `true_state`, `alarms` (dict of `{overload, breakage, chatter, thermal, reason}`), and `completed`.

## Project layout

```
cnc_sim/        physics, env, sensors, scenario, alarms, logger, gym_wrapper
scenarios/      nominal.yaml, chatter_smoke_test.yaml, worn_tool.yaml,
                coolant_failure.yaml, breakage_test.yaml, long_cut.yaml
tests/          test_physics.py + the seven §6 reliability tests + gym smoke tests
examples/       run_one_scenario.py
docs/           limitations.md, test_report.md
```

## Running tests

```bash
uv run pytest                  # full suite, 154 tests in ~5 s (incl. 5,000-run stability)
uv run pytest -m "not slow"    # fast subset only, ~1.7 s
```

See [`docs/test_report.md`](docs/test_report.md) for the per-test breakdown and verification status.

Reliability gate (plan §6):

| Test | File |
|---|---|
| Determinism — same seed → byte-identical CSV | `tests/test_determinism.py` |
| Bounds — outputs finite and physically bounded | `tests/test_bounds.py` |
| Monotonicity — Spearman ρ > 0.95 over 20-point sweeps | `tests/test_monotonicity.py` |
| Stability — 5,000 random envelopes, no NaN/Inf | `tests/test_stability.py` |
| Failure modes — each alarm fires when asked | `tests/test_failure_modes.py` |
| Trade-offs — Pareto front non-degenerate | `tests/test_tradeoffs.py` |
| Round-trip — scenario + log file formats stable | `tests/test_roundtrip.py` |

## License

MIT — see [`LICENSE`](LICENSE).

## Status

v0.1.0 — research-supporting code, API may change. Built against [`cnc_testbed_plan.md`](cnc_testbed_plan.md); see [`docs/limitations.md`](docs/limitations.md) for the full anti-claim list and [`docs/test_report.md`](docs/test_report.md) for the verification status.
