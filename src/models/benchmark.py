"""Leakage-safe forecasting benchmark with rolling-origin validation.

All lag features use a minimum lag of 24 hours, so every prediction for a
day-ahead horizon only relies on information available a day earlier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

try:  # XGBoost is optional; the benchmark runs without it.
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - depends on the environment
    XGBRegressor = None

TARGET = "consumption"
LAG_FEATURES = ("lag_24", "lag_168", "mean_same_hour_7d", "mean_prev_24h")
CALENDAR_FEATURES = ("hour", "day_of_week", "is_weekend", "occupied")
FEATURES = (*CALENDAR_FEATURES, *LAG_FEATURES)
MODEL_ORDER = ("Seasonal Naive 24h", "Seasonal Naive 168h", "Random Forest + lags", "XGBoost + lags")


def add_lag_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return one row per building-hour with lag features built from the past only."""
    required = {"timestamp", "building", "occupied", TARGET}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    frame = data[["timestamp", "building", "occupied", TARGET]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame["occupied"] = pd.to_numeric(frame["occupied"], errors="coerce")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    frame = frame.dropna().sort_values(["building", "timestamp"])

    parts = []
    for building, group in frame.groupby("building", sort=True):
        # Reindex to a regular hourly grid so shifts mean "hours ago", not "rows ago".
        series = group.set_index("timestamp")[TARGET]
        series = series[~series.index.duplicated(keep="first")]
        grid = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="h"))
        out = pd.DataFrame({TARGET: grid})
        out["lag_24"] = grid.shift(24)
        out["lag_168"] = grid.shift(168)
        out["mean_same_hour_7d"] = pd.concat([grid.shift(24 * k) for k in range(1, 8)], axis=1).mean(axis=1, skipna=False)
        out["mean_prev_24h"] = grid.shift(24).rolling(24, min_periods=24).mean()
        out["building"] = building
        occupied = group.set_index("timestamp")["occupied"]
        occupied = occupied[~occupied.index.duplicated(keep="first")]
        out["occupied"] = occupied.reindex(out.index)
        out.index.name = "timestamp"
        parts.append(out.reset_index())
    result = pd.concat(parts, ignore_index=True)
    result["hour"] = result["timestamp"].dt.hour
    result["day_of_week"] = result["timestamp"].dt.day_of_week
    result["is_weekend"] = (result["day_of_week"] >= 5).astype(int)
    return result.dropna(subset=[TARGET, "occupied"])


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = actual - predicted
    nonzero = actual > 0
    mape = float(np.mean(np.abs(error[nonzero]) / actual[nonzero]) * 100) if nonzero.any() else float("nan")
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAPE": mape,
    }


def _fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    if name == "Seasonal Naive 24h":
        return test["lag_24"].to_numpy()
    if name == "Seasonal Naive 168h":
        return test["lag_168"].to_numpy()
    codes = {b: i for i, b in enumerate(sorted(train["building"].unique()))}
    columns = [*FEATURES, "building_code"]
    x_train = train.assign(building_code=train["building"].map(codes))[columns]
    x_test = test.assign(building_code=test["building"].map(codes))[columns]
    if name == "Random Forest + lags":
        model = RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=-1)
    elif name == "XGBoost + lags":
        model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.9, random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"Unknown model: {name}")
    model.fit(x_train, train[TARGET])
    return np.maximum(model.predict(x_test), 0)


def available_models() -> list[str]:
    return [m for m in MODEL_ORDER if m != "XGBoost + lags" or XGBRegressor is not None]


def rolling_origin_benchmark(data: pd.DataFrame, folds: int = 4, horizon_hours: int = 24 * 7) -> dict:
    """Compare models on `folds` consecutive test windows, each trained only on earlier data.

    Returns a summary table (mean across folds, lower is better), per-fold metrics and
    the models that were skipped. Rows without enough history for a lag are excluded
    for every model so that all models are scored on identical rows.
    """
    if folds < 1 or horizon_hours < 24:
        raise ValueError("folds must be >= 1 and horizon_hours >= 24.")
    frame = add_lag_features(data).dropna(subset=list(LAG_FEATURES))
    times = np.sort(frame["timestamp"].unique())
    needed = (folds + 1) * horizon_hours
    if len(times) < needed:
        raise ValueError(
            f"Rolling validation needs at least {needed} usable hourly timestamps "
            f"({folds} folds x {horizon_hours} h + training data); found {len(times)}."
        )

    rows = []
    for fold in range(folds):
        test_end = len(times) - (folds - 1 - fold) * horizon_hours
        test_start = test_end - horizon_hours
        start_time, end_time = pd.Timestamp(times[test_start]), pd.Timestamp(times[test_end - 1])
        train = frame[frame["timestamp"] < start_time]
        test = frame[(frame["timestamp"] >= start_time) & (frame["timestamp"] <= end_time)]
        for name in available_models():
            pred = _fit_predict(name, train, test)
            rows.append({"fold": fold + 1, "model": name, "test_start": start_time, "test_end": end_time, **_metrics(test[TARGET].to_numpy(), pred)})
    per_fold = pd.DataFrame(rows)
    summary = per_fold.groupby("model")[["MAE", "RMSE", "MAPE"]].mean().reindex(available_models()).reset_index()
    skipped = [] if XGBRegressor is not None else ["XGBoost + lags (xgboost not installed)"]
    best = summary.loc[summary["MAE"].idxmin(), "model"]
    return {"summary": summary, "per_fold": per_fold, "best_model": str(best), "skipped": skipped,
            "folds": folds, "horizon_hours": horizon_hours}
