"""Context-aware anomaly detection with per-building baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd

SEVERITY_BINS = (("high", 8.0), ("medium", 6.0), ("low", 0.0))


def detect_anomalies(data: pd.DataFrame, threshold: float = 4.0, min_samples: int = 8, window_days: int = 21) -> pd.DataFrame:
    """Flag readings that are unusual for their own building, hour and day type.

    The reference for each reading is the rolling median (+-`window_days`) of the same
    building, hour of day and weekday/weekend group; spread is the rolling median
    absolute deviation (MAD). A
    reading is flagged when its robust z-score exceeds `threshold`. Large buildings are
    therefore not flagged just for being large. Detection is retrospective: baselines
    use data on both sides of each reading within the window.
    """
    required = {"timestamp", "building", "consumption"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if threshold <= 0:
        raise ValueError("threshold must be positive.")

    frame = data[["timestamp", "building", "consumption"]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame["consumption"] = pd.to_numeric(frame["consumption"], errors="coerce")
    frame = frame.dropna().reset_index(drop=True)
    frame["hour"] = frame["timestamp"].dt.hour
    frame["day_type"] = np.where(frame["timestamp"].dt.day_of_week >= 5, "weekend", "weekday")

    # Local baseline: median of the same building/hour/day type within +-window_days.
    # A moving window follows seasonal drift and permanent level shifts (e.g. a schedule change).
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    frame["expected"] = np.nan
    frame["mad"] = np.nan
    frame["n"] = 0
    window = f"{2 * window_days + 1}D"
    for _, idx in frame.groupby(["building", "hour", "day_type"]).groups.items():
        part = frame.loc[idx].set_index("timestamp")["consumption"]
        roll = part.rolling(window, center=True, min_periods=min_samples)
        med = roll.median()
        dev = (part - med).abs()
        frame.loc[idx, "expected"] = med.to_numpy()
        frame.loc[idx, "mad"] = dev.rolling(window, center=True, min_periods=min_samples).median().to_numpy()
        frame.loc[idx, "n"] = roll.count().to_numpy()
    frame = frame.dropna(subset=["expected", "mad"])
    # Floor the spread so near-constant loads do not create huge z-scores from tiny changes.
    floor = np.maximum(0.05 * frame["expected"].abs(), 1e-6)
    scale = np.maximum(1.4826 * frame["mad"], floor)
    frame["z_score"] = (frame["consumption"] - frame["expected"]) / scale
    frame["deviation_pct"] = (frame["consumption"] - frame["expected"]) / frame["expected"].replace(0, np.nan) * 100

    flagged = frame[(frame["z_score"].abs() > threshold) & (frame["n"] >= min_samples)].copy()
    if flagged.empty:
        return pd.DataFrame(columns=["timestamp", "building", "consumption", "expected", "deviation_pct",
                                     "z_score", "severity", "direction", "explanation", "suggested_check"])

    def severity(z: float) -> str:
        for label, limit in SEVERITY_BINS:
            if abs(z) >= limit:
                return label
        return "low"

    flagged["severity"] = flagged["z_score"].map(severity)
    flagged["direction"] = np.where(flagged["z_score"] > 0, "above", "below")
    flagged["explanation"] = flagged.apply(
        lambda r: (f"{r['consumption']:.1f} kWh is {abs(r['deviation_pct']):.0f}% {r['direction']} the usual "
                   f"{r['expected']:.1f} kWh for {r['building']} at {int(r['hour']):02d}:00 on a {r['day_type']} "
                   f"(robust z = {r['z_score']:.1f}, based on {int(r['n'])} similar hours)."), axis=1)
    flagged["suggested_check"] = np.where(
        flagged["direction"] == "above",
        "Check for equipment left running, unscheduled events or meter spikes before assuming a fault.",
        "Check for a meter outage, data gap or planned shutdown; a low reading is not necessarily saving.",
    )
    order = {"high": 0, "medium": 1, "low": 2}
    flagged = flagged.assign(_o=flagged["severity"].map(order)).sort_values(["_o", "z_score"], key=lambda s: s if s.name == "_o" else -s.abs())
    cols = ["timestamp", "building", "consumption", "expected", "deviation_pct", "z_score",
            "severity", "direction", "explanation", "suggested_check"]
    return flagged[cols].reset_index(drop=True)
