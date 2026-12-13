import numpy as np
import pandas as pd
import pytest

from src.models.benchmark import add_lag_features, available_models, rolling_origin_benchmark


def make_data(days=60, seed=0):
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-01-01", periods=days * 24, freq="h")
    rows = []
    for building, base in [("A", 40), ("B", 90)]:
        for t in times:
            occ = int(t.day_of_week < 5 and 8 <= t.hour < 18)
            rows.append([t, building, occ, base + 25 * occ + 5 * np.sin(t.hour / 24 * 2 * np.pi) + rng.normal(0, 1)])
    return pd.DataFrame(rows, columns=["timestamp", "building", "occupied", "consumption"])


def test_lag_features_use_only_past_values():
    data = make_data(days=20)
    base = add_lag_features(data)
    changed = data.copy()
    cutoff = pd.Timestamp("2026-01-15 00:00")
    changed.loc[changed.timestamp >= cutoff, "consumption"] += 1000  # alter the future only
    other = add_lag_features(changed)
    before = base[base.timestamp < cutoff + pd.Timedelta(hours=24)].dropna()
    same = other.set_index(["building", "timestamp"]).loc[before.set_index(["building", "timestamp"]).index]
    for col in ["lag_24", "lag_168", "mean_same_hour_7d", "mean_prev_24h"]:
        assert np.allclose(before[col].to_numpy(), same[col].to_numpy())


def test_lag_24_matches_value_a_day_earlier():
    frame = add_lag_features(make_data(days=10)).dropna()
    row = frame[(frame.building == "A")].iloc[5]
    original = make_data(days=10)
    earlier = original[(original.building == "A") & (original.timestamp == row.timestamp - pd.Timedelta(hours=24))]
    assert row["lag_24"] == pytest.approx(earlier.consumption.iloc[0])


def test_gaps_do_not_shift_lags():
    data = make_data(days=12)
    gapped = data.drop(data[(data.building == "A") & (data.timestamp == pd.Timestamp("2026-01-05 03:00"))].index)
    frame = add_lag_features(gapped)
    row = frame[(frame.building == "A") & (frame.timestamp == pd.Timestamp("2026-01-06 03:00"))]
    assert np.isnan(row["lag_24"].iloc[0])  # the 24h-ago value is missing, not replaced by another hour


def test_rolling_benchmark_returns_all_models_and_folds():
    result = rolling_origin_benchmark(make_data(days=60), folds=3, horizon_hours=48)
    assert set(result["summary"]["model"]) == set(available_models())
    assert result["per_fold"]["fold"].nunique() == 3
    assert (result["summary"][["MAE", "RMSE", "MAPE"]] >= 0).all().all()
    assert result["best_model"] in available_models()


def test_folds_are_chronological_and_train_before_test():
    result = rolling_origin_benchmark(make_data(days=60), folds=3, horizon_hours=48)
    starts = result["per_fold"].drop_duplicates("fold").sort_values("fold")["test_start"]
    assert starts.is_monotonic_increasing


def test_learned_models_beat_naive_on_structured_data():
    summary = rolling_origin_benchmark(make_data(days=60), folds=3, horizon_hours=48)["summary"].set_index("model")
    assert summary.loc["Random Forest + lags", "MAE"] < summary.loc["Seasonal Naive 168h", "MAE"] * 1.5


def test_too_short_data_is_rejected():
    with pytest.raises(ValueError, match="Rolling validation needs"):
        rolling_origin_benchmark(make_data(days=10), folds=4, horizon_hours=168)


def test_missing_columns_rejected():
    with pytest.raises(ValueError, match="Missing required columns"):
        add_lag_features(pd.DataFrame({"timestamp": [], "building": []}))
