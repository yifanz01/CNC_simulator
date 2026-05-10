"""Time-series and run-summary logging in CSV/Parquet."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class RunLogger:
    """Append-only time-series buffer with a run summary at the end.

    Designed for short runs (thousands of steps). For longer runs, swap in a
    streaming Parquet writer — out of scope for v1.
    """

    rows: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def log(self, row: Mapping[str, Any]) -> None:
        self.rows.append(dict(row))

    def to_dataframe(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame()
        return pd.DataFrame(self.rows)

    def write_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(path, index=False)
        return path

    def write_parquet(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_parquet(path, index=False)
        return path

    def finalize_summary(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        df = self.to_dataframe()
        summary: dict[str, Any] = {
            "n_steps": int(len(df)),
        }
        if not df.empty:
            numeric = df.select_dtypes(include="number")
            for col in numeric.columns:
                summary[f"{col}_final"] = float(numeric[col].iloc[-1])
                summary[f"{col}_max"] = float(numeric[col].max())
                summary[f"{col}_min"] = float(numeric[col].min())
        if extra:
            summary.update({k: v for k, v in extra.items()})
        self.summary = summary
        return summary
