"""Run one scenario end-to-end and dump a CSV log + summary.

Usage:
    uv run python examples/run_one_scenario.py [scenario] [--out path]

Default scenario is scenarios/nominal.yaml; default output is logs/<scenario>.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cnc_sim import CNCMillingEnv, RunLogger, load_scenario
from cnc_sim.env import TIME_SERIES_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scenario",
        nargs="?",
        default=str(Path(__file__).resolve().parent.parent / "scenarios" / "nominal.yaml"),
    )
    parser.add_argument("--out", default=None, help="output CSV path (default logs/<scenario>.csv)")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    scen_path = Path(args.scenario)
    scenario = load_scenario(scen_path)
    seed = args.seed if args.seed is not None else scenario.simulation.seed

    env = CNCMillingEnv(scenario, seed=seed)
    env.reset()

    log = RunLogger()
    while True:
        obs, terminated, truncated, info = env.step(None)
        row = {col: obs.get(col, 0.0) for col in TIME_SERIES_COLUMNS}
        for k in ("overload", "breakage", "chatter", "thermal"):
            row[f"alarm_{k}"] = bool(info["alarms"].get(k, False))
        log.log(row)
        if terminated or truncated:
            break

    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parent.parent / "logs" / f"{scen_path.stem}.csv"
    )
    log.write_csv(out_path)
    summary = log.finalize_summary(extra={
        "scenario": str(scen_path),
        "seed": seed,
        "alarm_reason": env.get_true_state()["alarm_reason"],
        "terminated": env.get_true_state()["terminated"],
        "truncated": env.get_true_state()["truncated"],
    })

    print(f"wrote log: {out_path}  ({summary['n_steps']} steps)")
    keys_to_print = (
        "scenario", "seed", "n_steps", "alarm_reason", "terminated", "truncated",
        "force_n_max", "power_w_max", "tool_temp_c_max", "workpiece_temp_c_max",
        "tool_wear_mm_max", "roughness_ra_mm_max", "dimensional_error_mm_max",
        "chatter_risk_max",
    )
    print(json.dumps({k: summary.get(k) for k in keys_to_print}, indent=2, default=str))


if __name__ == "__main__":
    main()
