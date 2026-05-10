"""Test 7 (§6): scenario / log file formats are stable through save+load."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cnc_sim import (
    CNCMillingEnv,
    RunLogger,
    dump_scenario,
    load_scenario,
)
from cnc_sim.env import TIME_SERIES_COLUMNS


SCEN_DIR = Path(__file__).resolve().parent.parent / "scenarios"


def _execute(env: CNCMillingEnv) -> RunLogger:
    log = RunLogger()
    while True:
        obs, terminated, truncated, info = env.step(None)
        row = {col: obs.get(col, 0.0) for col in TIME_SERIES_COLUMNS}
        for k in ("overload", "breakage", "chatter", "thermal"):
            row[f"alarm_{k}"] = bool(info["alarms"].get(k, False))
        log.log(row)
        if terminated or truncated:
            break
    return log


def test_scenario_yaml_roundtrip(tmp_path: Path):
    src = SCEN_DIR / "nominal.yaml"
    s1 = load_scenario(src)

    dst = tmp_path / "round.yaml"
    dump_scenario(s1, dst)
    s2 = load_scenario(dst)

    assert s1.model_dump() == s2.model_dump()


def test_csv_log_roundtrip(tmp_path: Path):
    s = load_scenario(SCEN_DIR / "nominal.yaml")
    env = CNCMillingEnv(s, seed=42)
    env.reset()
    log = _execute(env)

    csv_path = tmp_path / "run.csv"
    log.write_csv(csv_path)
    reloaded = pd.read_csv(csv_path)

    pd.testing.assert_frame_equal(log.to_dataframe().reset_index(drop=True), reloaded, check_dtype=False)


def test_parquet_log_roundtrip(tmp_path: Path):
    s = load_scenario(SCEN_DIR / "nominal.yaml")
    env = CNCMillingEnv(s, seed=42)
    env.reset()
    log = _execute(env)

    pq_path = tmp_path / "run.parquet"
    log.write_parquet(pq_path)
    reloaded = pd.read_parquet(pq_path)

    pd.testing.assert_frame_equal(log.to_dataframe().reset_index(drop=True), reloaded, check_dtype=False)


def test_run_can_be_reproduced_after_save_load(tmp_path: Path):
    src = SCEN_DIR / "nominal.yaml"
    s_a = load_scenario(src)
    dst = tmp_path / "round.yaml"
    dump_scenario(s_a, dst)
    s_b = load_scenario(dst)

    env_a = CNCMillingEnv(s_a, seed=42)
    env_a.reset()
    log_a = _execute(env_a).to_dataframe()

    env_b = CNCMillingEnv(s_b, seed=42)
    env_b.reset()
    log_b = _execute(env_b).to_dataframe()

    pd.testing.assert_frame_equal(log_a, log_b, check_exact=True)
