import pandas as pd
import pytest

from src.data.quality import analyze_data_quality


def sample_data():
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-09-01 08:00", "2026-09-01 10:00", "2026-09-01 08:00"]
            ),
            "building": ["Library", "Library", "Administration"],
            "occupied": [1, 1, 1],
            "consumption": [20.0, 24.0, 18.0],
        }
    )


def test_quality_summary_counts_readings_and_buildings():
    report = analyze_data_quality(sample_data())

    assert report["readings"] == 3
    assert report["buildings"] == 2
    assert report["hours_covered"] == 3


def test_quality_summary_detects_duplicate_building_timestamps():
    data = sample_data()
    data.loc[2, "building"] = "Library"

    report = analyze_data_quality(data)

    assert report["duplicate_readings"] == 1


def test_quality_summary_detects_hourly_gaps():
    report = analyze_data_quality(sample_data())

    assert report["hourly_gaps"] == 1


def test_quality_summary_handles_empty_data():
    report = analyze_data_quality(sample_data().iloc[0:0])

    assert report["readings"] == 0
    assert report["start"] is None


def test_quality_summary_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        analyze_data_quality(pd.DataFrame({"timestamp": []}))
