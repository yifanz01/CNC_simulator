"""Test 1 (§6): same scenario + same seed → byte-identical CSV output."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cnc_sim import CNCMillingEnv, RunLogger, load_scenario
from cnc_sim.env import TIME_SERIES_COLUMNS


SCEN_DIR = Path(__file__).resolve().parent.parent / "scenarios"


def _run_to_log(scenario_path: Path, seed: int) -> pd.DataFrame:
    s = load_scenario(scenario_path)
    env = CNCMillingEnv(s, seed=seed)
    env.reset()
    log = RunLogger()
    while True:
        obs, terminated, truncated, info = env.step(None)
        # Log a dict of all columns from obs in canonical order
        row = {col: obs.get(col, info.get("alarms", {}).get(col, 0.0)) for col in TIME_SERIES_COLUMNS}
        # alarm flags live in info, not obs — pull them in explicitly
        alarms = info.get("alarms", {})
        for k in ("overload", "breakage", "chatter", "thermal"):
            row[f"alarm_{k}"] = bool(alarms.get(k, False))
        log.log(row)
        if terminated or truncated:
            break
    return log.to_dataframe()


@pytest.mark.parametrize(
    "scenario_name",
    ["nominal.yaml", "chatter_smoke_test.yaml", "worn_tool.yaml"],
)
def test_byte_identical_two_runs(scenario_name: str, tmp_path: Path):
    scen = SCEN_DIR / scenario_name
    df1 = _run_to_log(scen, seed=42)
    df2 = _run_to_log(scen, seed=42)
    pd.testing.assert_frame_equal(df1, df2, check_exact=True)


def test_csv_byte_identical(tmp_path: Path):
    scen = SCEN_DIR / "nominal.yaml"
    df1 = _run_to_log(scen, seed=123)
    df2 = _run_to_log(scen, seed=123)
    p1 = tmp_path / "run1.csv"
    p2 = tmp_path / "run2.csv"
    df1.to_csv(p1, index=False)
    df2.to_csv(p2, index=False)
    assert p1.read_bytes() == p2.read_bytes()


def test_different_seed_different_output():
    scen = SCEN_DIR / "nominal.yaml"
    df1 = _run_to_log(scen, seed=42)
    df2 = _run_to_log(scen, seed=43)
    # noisy channels should differ; some channels (kinematics) may be equal
    assert not df1.equals(df2)
