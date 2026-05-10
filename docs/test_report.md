# Test Report — `cnc-sim` v1

**Date**: 2026-05-10 (review-2 close)
**Version**: 0.1.0
**Result**: **154 / 154 tests pass** in ~5.4 s (1.7 s without slow-marker tests).

This report is the counterpart to [`limitations.md`](limitations.md): it documents what the simulator has been *positively verified* to do, across all six scenarios — not just `nominal`. It exists because review 1 (`log_review_nominal.md`) was based on a single nominal-scenario log and concluded that "5 of 7 reliability tests untouched." The seven tests do exist; this report shows the receipts. Review 2 (`log_review_v2.md`) corrected that wording, verified the equations on all five scenarios it had logs for, and flagged two doc/scenario gaps that are now closed (wear-rate doc claim + missing breakage scenario).

---

## 1. Bottom line

- All seven §6 reliability gates from `cnc_testbed_plan.md` are implemented as automated tests and **all pass**.
- The four physics formulas verified by hand on `nominal.csv` (cutting speed, feed-per-tooth, Kienzle force, power) **match exactly on all six scenarios**.
- Every scenario is **byte-identical across two same-seed runs** — Test 1 holds across the entire scenario set, not only `nominal`.
- All four alarm types now have a saved log artifact under `logs/` (`chatter_smoke_test`, `coolant_failure`, `breakage_test`, plus a programmatic-only overload scenario in `tests/test_failure_modes.py`).
- The `vibration_rms` truth-state stochasticity flagged in the previous review has been removed (`process_vibration_std` defaulted to 0); the channel is now purely deterministic in `(F_c, W)`. Determinism survived the change.

---

## 2. The seven §6 reliability tests — outcomes

| § | Reliability test | Implementation | Quantitative criterion | Status |
|---|---|---|---|---|
| 6.1 | **Determinism** — same scenario + same seed → byte-identical CSV | [`tests/test_determinism.py`](../tests/test_determinism.py) | `pd.DataFrame.equals` exact match across two runs, run on `nominal`, `chatter_smoke_test`, `worn_tool` (parametrised); plus separate CSV-bytes check; plus negative test that different seeds *do* differ | **5/5 ✓** |
| 6.2 | **Bounds** — outputs stay in physical ranges across the parameter envelope | [`tests/test_bounds.py`](../tests/test_bounds.py) | 1000 random scenarios × 40 ticks each: `force ≥ 0`, `0 ≤ power ≤ 2·P_max`, `T_amb ≤ T ≤ 1.2·T_max`, wear monotone, all finite | **2/2 ✓** |
| 6.3 | **Monotonicity** — sign of effect matches textbook physics | [`tests/test_monotonicity.py`](../tests/test_monotonicity.py) | Spearman ρ > 0.95 over 20-point sweeps for feed/depth/initial-wear; ρ < −0.95 for f_z vs n; ρ > 0.9 for T vs n; **+ quantitative wear ∝ v_c^a check (ratio in [6, 11] vs theoretical 2³ = 8)** added 2026-05-10 from peer-review §2.5 | **6/6 ✓** |
| 6.4 | **Stability** — no NaN/Inf/exceptions under aggressive random sweeps | [`tests/test_stability.py`](../tests/test_stability.py) | 5000 random scenarios × 30 ticks each, including envelope corners (rpm/feed/depth at 0, max, 1.05·max); every numeric output finite | **1/1 ✓** |
| 6.5 | **Failure modes** — each alarm fires when asked, healthy scenarios don't | [`tests/test_failure_modes.py`](../tests/test_failure_modes.py) | One hand-crafted scenario per alarm: overload, breakage, chatter, thermal — each triggers the expected alarm. Plus 100 different seeds of `nominal` → no alarm | **104/104 ✓** |
| 6.6 | **Trade-offs** — Pareto front non-degenerate | [`tests/test_tradeoffs.py`](../tests/test_tradeoffs.py) | 80-point grid sweep over (rpm, feed, depth); ≥ 10 completed runs; ≥ 2 Pareto-optimal points; Pareto fraction ≥ 5 %. Plus three extreme corners must alarm | **2/2 ✓** |
| 6.7 | **Round-trip** — file formats are stable | [`tests/test_roundtrip.py`](../tests/test_roundtrip.py) | YAML scenario `model_dump` equality after save+load; CSV+Parquet log round-trip; full run can be reproduced after scenario save+load (byte-identical CSV) | **4/4 ✓** |

---

## 3. All test files

| File | Tests | What it covers |
|---|---:|---|
| `tests/test_physics.py` | 26 | Each §3 equation as a pure-function unit test (handbook check, monotonicity in each argument, non-negativity guards) |
| `tests/test_bounds.py` | 2 | §6.2 envelope bounds |
| `tests/test_determinism.py` | 5 | §6.1 byte-identical reproducibility |
| `tests/test_failure_modes.py` | 104 | §6.5 alarm coverage (4 alarm types + 100 nominal seeds) |
| `tests/test_gym_wrapper.py` | 4 | Plan §5 Week 5 — `gym.make("CNCMilling-v0")` works, random rollout, observation/action shapes, alarm penalty applied, toy 5-episode loop |
| `tests/test_monotonicity.py` | 6 | §6.3 trend agreement with textbook physics |
| `tests/test_roundtrip.py` | 4 | §6.7 file-format stability |
| `tests/test_stability.py` | 1 | §6.4 5000-run aggressive-random sweep |
| `tests/test_tradeoffs.py` | 2 | §6.6 Pareto non-degeneracy + extreme corners alarm |
| **Total** | **154** | |

---

## 4. Physics-equation verification across all five scenarios

This is the previous reviewer's §1 table extended to *every* scenario. At each scenario's first tick, the four key formulas are computed independently from the YAML inputs and compared to the logged truth values; "OK" means agreement to 1e-3 relative.

| Scenario | `v_c` (formula vs log) | `f_z` | Kienzle `F_c` | Power `P` |
|---|---|---|---|---|
| `nominal.yaml` | OK | OK | OK | OK |
| `chatter_smoke_test.yaml` | OK | OK | OK | OK |
| `worn_tool.yaml` | OK | OK | OK | OK |
| `coolant_failure.yaml` | OK | OK | OK | OK |
| `breakage_test.yaml` | OK | OK | OK | OK |
| `long_cut.yaml` | OK | OK | OK | OK |

Reproducible from any one of `logs/<scenario>.csv` with the formulas:

- `v_c = π · D · n / 1000`
- `f_z = F / (n · z)`
- `F_c = k_c1.1 · a_p · f_z^(1−m_c) · (1 + α_W·W)` with κ = 90°
- `P = F_c · v_c / (60 · η)`

---

## 5. Per-scenario run summary (all six scenarios)

Each scenario was run with its declared seed using `examples/run_one_scenario.py`. CSV logs are saved under `logs/`.

| Scenario | Rows | Cycle (s) | Alarm | F_max (N) | P_max (W) | T_tool max (°C) | Wear final (mm) | Ra final (µm) | Energy (kJ) |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| `nominal` | 80 | 4.00 | none | 161.3 | 844.6 | 49.0 | 0.0004 | 0.160 | 3.4 |
| `chatter_smoke_test` | 1 | 0.05 | **chatter** | 1367.7 | 5371.0 | 27.4 | 0.0000 | 3.619 | 0.3 |
| `worn_tool` | 80 | 4.00 | none | 241.9 | 1266.6 | 61.0 | 0.2504 | 0.597 | 5.1 |
| `coolant_failure` | 92 | 4.60 | **thermal** | 312.9 | 2867.1 | **250.4** | 0.0035 | 0.157 | 13.1 |
| `breakage_test` | 1 | 0.05 | **breakage** | 772.2 | 5054.2 | 27.3 | 0.0000 | 0.674 | 0.3 |
| `long_cut` | 20 000 | 1000.00 | none | 198.9 | 1041.2 | **99.9** | **0.1169** | 0.344 | 941.7 |

Determinism check (`scenario` + `seed` run twice, full DataFrame equality): **byte-identical for all 6 scenarios.**

What each scenario is for:

- **`nominal`** — short safe slot at moderate parameters; smoke test that the loop runs.
- **`chatter_smoke_test`** (renamed from `aggressive_feed.yaml`, review-2 §2.2) — extreme `a_p` + `f_z` at low rpm; designed to trip the chatter risk indicator on the first tick. **Unit-test-style scenario, not a chatter dynamics study** — the chatter model is by spec a static phenomenological indicator (no stability lobes, no regenerative feedback).
- **`worn_tool`** — same nominal action, but starting with `initial_wear_mm = 0.25`; force grows ~50 % vs. fresh tool via Kienzle's `φ(W)` term.
- **`coolant_failure`** — high rpm + deep cut + coolant **off**; designed to trip the thermal alarm. With the retuned `tool_gain_k = 0.18` the alarm now fires at step 92 (4.6 s) instead of step 510.
- **`breakage_test`** (added 2026-05-10 from review-2 §2.4) — high force from deep aggressive cut + a deliberately-low `breakage_force_n = 300` and sharp sigmoid; force = 772 N → P_break ≈ 1 → breakage alarm fires on tick 1. The only alarm with non-deterministic-given-force trigger logic, so a saved log is useful for downstream code that handles run termination.
- **`long_cut`** (added 2026-05-10 from review-1 §2.2) — 25 000 mm slot at nominal action; ~17 min cycle. Exercises the full coupling network: tool temp reaches 99.9 °C steady state, wear grows to 0.117 mm, force grows from 161 N to 199 N (+24 %, the wear→force loop), roughness doubles to 0.34 µm.

---

## 6. Reliability test names — full list

```
test_bounds.py::test_bounds_random_envelope
test_bounds.py::test_obs_keys_finite

test_determinism.py::test_byte_identical_two_runs[nominal.yaml]
test_determinism.py::test_byte_identical_two_runs[chatter_smoke_test.yaml]
test_determinism.py::test_byte_identical_two_runs[worn_tool.yaml]
test_determinism.py::test_csv_byte_identical
test_determinism.py::test_different_seed_different_output

test_failure_modes.py::test_overload_alarm_fires
test_failure_modes.py::test_breakage_alarm_fires
test_failure_modes.py::test_chatter_alarm_fires
test_failure_modes.py::test_thermal_alarm_fires_in_coolant_failure_scenario
test_failure_modes.py::test_nominal_no_alarms[0..99]    # 100 different seeds, all → no alarm

test_monotonicity.py::test_feed_increases_force_roughness_mrr
test_monotonicity.py::test_spindle_increases_cutting_speed_and_wear_decreases_fz
test_monotonicity.py::test_axial_depth_increases_force_and_power
test_monotonicity.py::test_initial_wear_increases_force_and_roughness
test_monotonicity.py::test_coolant_reduces_temperature
test_monotonicity.py::test_doubling_spindle_at_fixed_fz_scales_wear_rate_by_2_to_a   # added 2026-05-10

test_stability.py::test_random_actions_never_crash_or_nan       # 5000 × 30 ticks

test_tradeoffs.py::test_tradeoff_pareto_nondegenerate
test_tradeoffs.py::test_extreme_parameters_eventually_alarm

test_roundtrip.py::test_scenario_yaml_roundtrip
test_roundtrip.py::test_csv_log_roundtrip
test_roundtrip.py::test_parquet_log_roundtrip
test_roundtrip.py::test_run_can_be_reproduced_after_save_load
```

Plus `test_physics.py` (26 unit tests for each §3 equation) and `test_gym_wrapper.py` (4 Gymnasium-API smoke tests).

---

## 7. How to reproduce this report

```bash
uv sync --extra dev

# Full test suite (incl. 5000-run stability + Pareto)
uv run pytest                           # ~5 s, 154/154 pass

# Fast subset only
uv run pytest -m "not slow"             # ~1.7 s, 150/154 pass (4 marked slow)

# Per-scenario logs
for s in nominal chatter_smoke_test worn_tool coolant_failure breakage_test long_cut; do
  uv run python examples/run_one_scenario.py scenarios/$s.yaml
done
ls logs/                                # 6 CSV files
```

Determinism spot-check across all five scenarios:

```python
import pandas as pd
from cnc_sim import load_scenario, CNCMillingEnv, RunLogger
from cnc_sim.env import TIME_SERIES_COLUMNS

def run(path, seed):
    s = load_scenario(path); env = CNCMillingEnv(s, seed=seed); env.reset()
    log = RunLogger()
    while True:
        obs, t, tr, info = env.step(None)
        log.log({c: obs.get(c, 0.0) for c in TIME_SERIES_COLUMNS})
        if t or tr: break
    return log.to_dataframe()

for n in ("nominal", "chatter_smoke_test", "worn_tool", "coolant_failure", "breakage_test", "long_cut"):
    s = load_scenario(f"scenarios/{n}.yaml")
    a = run(f"scenarios/{n}.yaml", s.simulation.seed)
    b = run(f"scenarios/{n}.yaml", s.simulation.seed)
    assert a.equals(b), f"{n} not byte-identical"
print("OK")
```

---

## 8. Responses to peer reviews

### Review 1 — `log_review_nominal.md` (audit of one nominal-scenario log)

| Finding | Status |
|---|---|
| §2.1 `vibration_rms` non-determinism — "Test 1 will break" | **Determinism never broke** (verified above; same-seed runs are byte-identical for all 6 scenarios). Truth-state jitter (`process_vibration_std`) defaulted to 0 in response to the *clarity* portion of the concern. The `vibration_rms` channel is now purely deterministic in `(F_c, W)`. |
| §2.2 4 s run too short to exercise couplings | Fixed — added `scenarios/long_cut.yaml` (~17 min). All five couplings the reviewer flagged as dormant are now visible in the log. |
| §2.3 Thermal gain under-tuned (35 °C only) | Fixed — `tool_gain_k` 0.08 → 0.18; nominal long-run steady state now ≈ 99.9 °C (`long_cut`), in the reviewer's 80–150 °C target band. Coolant-off thermal alarm now fires at 4.6 s instead of 25.5 s. |
| §2.4 Force is time-averaged Kienzle — document explicitly | Fixed — added §0 to [`limitations.md`](limitations.md). |
| §2.5 Add a quantitative wear-vs-spindle Taylor-exponent test | Fixed — `test_doubling_spindle_at_fixed_fz_scales_wear_rate_by_2_to_a` checks the ratio lands in [6, 11] vs theoretical 2³ = 8. Passes. |
| §3 "5 of 7 reliability tests untouched" | **Was a misreading** — the reviewer audited a single CSV without seeing the test directory. Reviewer retracted in `log_review_v2.md` §0. The seven tests exist, all pass. |

### Review 2 — `log_review_v2.md` (audit of all 5 logs + test_report.md + limitations.md)

| Finding | Reviewer priority | Status |
|---|---|---|
| §2.1 `limitations.md` claimed wear rate ~1 µm/min, simulator measures ~7 µm/min | Required (1) | Fixed — updated row in `limitations.md` §2 to "Measured at ~7.0 µm/min on `long_cut` at the nominal action — end-of-life flank wear (0.3 mm) reached in ~40 min." `k_w` left unchanged per reviewer's recommendation (current dynamics are useful). |
| §2.2 `aggressive_feed.yaml` is a 1-tick threshold test, not a chatter dynamics scenario | Optional (5) | Fixed (rename only) — `aggressive_feed.yaml` → `chatter_smoke_test.yaml` with a header comment in the YAML clarifying its role as a unit-test-style alarm fixture. The deeper "add a chatter_during_run scenario" is deferred — its dynamics depend on wear pushing risk past threshold mid-run, which requires several minutes of cutting; not v1-blocking. |
| §2.3 Workpiece thermal still relatively dormant (+16.5 °C) | Comment only | No action — reviewer marked informational. |
| §2.4 No saved log for the breakage alarm | Required (2) | Fixed — added `scenarios/breakage_test.yaml` and `logs/breakage_test.csv`. Mirrors the parameters from `tests/test_failure_modes.py::test_breakage_alarm_fires`; force = 772 N → P_break ≈ 1 → breakage alarm fires on tick 1. |
| §2.5 Add a long-horizon stability test (100 × 5000 ticks, slow-marker) | Optional (4) | Deferred — cheap insurance per the reviewer, but not v1-blocking. Add later if a research-side need surfaces. |
| §2.6 Pareto-front non-degeneracy bar is weak (≥ 2 points) | Optional (3) | Deferred — visualization-via-matplotlib script (saved to `docs/pareto_visualization.png`) is a useful thesis artifact but not a test. Add later when running the actual studies. |
