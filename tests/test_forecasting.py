import numpy as np
import pandas as pd
import pytest

from src.models.forecasting import (
    FEATURE_COLUMNS,
    build_future_features,
    evaluate_forecaster,
    prepare_forecasting_features,
    train_forecaster,
)


def sample_data(hours=24 * 14):
    timestamps = pd.date_range("2026-09-01", periods=hours, freq="h")
    rows = []
    for building, base in [("Library", 20), ("Laboratories", 30)]:
        for timestamp in timestamps:
            occupied = int(timestamp.day_of_week < 5 and 8 <= timestamp.hour < 18)
            consumption = base + occupied * 12 + 3 * np.sin(timestamp.hour * np.pi / 12)
            rows.append([timestamp, building, occupied, consumption])
    return pd.DataFrame(rows, columns=["timestamp", "building", "occupied", "consumption"])


def test_feature_preparation_creates_calendar_features():
    frame, codes = prepare_forecasting_features(sample_data())

    assert set(FEATURE_COLUMNS).issubset(frame.columns)
    assert codes == {"Laboratories": 0, "Library": 1}


def test_chronological_evaluation_returns_regression_metrics():
    report = evaluate_forecaster(sample_data())

    assert report["train_rows"] > 0
    assert report["test_rows"] > 0
    assert report["mae"] >= 0
    assert report["rmse"] >= 0
    assert np.isfinite(report["r2"])
    assert report["cutoff"] > pd.Timestamp("2026-09-01")


def test_training_returns_model_and_building_mapping():
    model, codes = train_forecaster(sample_data())

    assert model.n_estimators == 200
    assert "Library" in codes


def test_future_features_use_expected_occupancy_schedule():
    timestamps = pd.DatetimeIndex(["2026-09-07 09:00", "2026-09-06 09:00"])
    features = build_future_features(timestamps, "Library", {"Library": 0})

    assert features.loc[0, "occupied"] == 1
    assert features.loc[1, "occupied"] == 0


def test_future_features_reject_unknown_building():
    with pytest.raises(ValueError, match="Unknown building"):
        build_future_features(pd.date_range("2026-09-01", periods=2, freq="h"), "Unknown", {"Library": 0})


def test_evaluation_rejects_too_few_timestamps():
    with pytest.raises(ValueError, match="five distinct timestamps"):
        evaluate_forecaster(sample_data(hours=4))
