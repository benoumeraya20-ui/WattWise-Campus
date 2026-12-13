import numpy as np
import pandas as pd
import pytest

from src.models.anomaly import detect_anomalies


def make_data(days=60, seed=1):
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-01-01", periods=days * 24, freq="h")
    rows = []
    for building, base in [("Small", 10), ("Large", 400)]:
        for t in times:
            rows.append([t, building, base * (1.5 if 8 <= t.hour < 18 else 1) + rng.normal(0, base * 0.02)])
    return pd.DataFrame(rows, columns=["timestamp", "building", "consumption"])


def test_large_building_is_not_flagged_for_being_large():
    result = detect_anomalies(make_data())
    assert len(result) < 0.02 * 60 * 24 * 2


def test_injected_spike_is_found_with_context():
    data = make_data()
    target = pd.Timestamp("2026-02-10 03:00")
    mask = (data.building == "Small") & (data.timestamp == target)
    data.loc[mask, "consumption"] = 60
    result = detect_anomalies(data)
    hit = result[(result.building == "Small") & (result.timestamp == target)]
    assert len(hit) == 1
    assert hit.iloc[0]["direction"] == "above"
    assert hit.iloc[0]["severity"] == "high"
    assert "above the usual" in hit.iloc[0]["explanation"]


def test_value_normal_for_daytime_is_anomalous_at_night():
    data = make_data()
    target = pd.Timestamp("2026-02-11 02:00")
    data.loc[(data.building == "Large") & (data.timestamp == target), "consumption"] = 600  # normal at noon, not at 2am
    result = detect_anomalies(data)
    assert ((result.building == "Large") & (result.timestamp == target)).any()


def test_level_shift_is_followed_by_local_baseline():
    data = make_data(days=90)
    data.loc[(data.building == "Small") & (data.timestamp >= "2026-02-15"), "consumption"] *= 2
    result = detect_anomalies(data)
    after = result[(result.building == "Small") & (result.timestamp >= "2026-02-25")]
    assert len(after) < 20


def test_low_readings_get_cautious_advice():
    data = make_data()
    target = pd.Timestamp("2026-02-12 12:00")
    data.loc[(data.building == "Large") & (data.timestamp == target), "consumption"] = 5
    row = detect_anomalies(data).query("building == 'Large' and timestamp == @target").iloc[0]
    assert row["direction"] == "below"
    assert "not necessarily saving" in row["suggested_check"]


def test_output_columns_and_empty_case():
    result = detect_anomalies(make_data(days=3))
    assert {"timestamp", "building", "consumption", "expected", "severity", "explanation", "suggested_check"} <= set(result.columns)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="Missing required columns"):
        detect_anomalies(pd.DataFrame({"timestamp": []}))
    with pytest.raises(ValueError, match="positive"):
        detect_anomalies(make_data(days=3), threshold=0)
