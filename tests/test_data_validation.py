import pandas as pd
import pytest

from src.data.validation import validate_energy_data


def valid_data():
    return pd.DataFrame(
        {
            "timestamp": ["2026-09-01 08:00:00"],
            "building": ["Administration"],
            "occupied": [1],
            "consumption": [32.5],
        }
    )


def test_valid_data_is_normalized_without_mutating_input():
    data = valid_data()
    result = validate_energy_data(data)

    assert pd.api.types.is_datetime64_any_dtype(result["timestamp"])
    assert result.loc[0, "consumption"] == 32.5
    assert list(data.columns) == ["timestamp", "building", "occupied", "consumption"]


def test_missing_column_is_rejected():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_energy_data(valid_data().drop(columns=["occupied"]))


def test_negative_consumption_is_rejected():
    data = valid_data()
    data.loc[0, "consumption"] = -1

    with pytest.raises(ValueError, match="cannot be negative"):
        validate_energy_data(data)


def test_invalid_occupancy_is_rejected():
    data = valid_data()
    data.loc[0, "occupied"] = 2

    with pytest.raises(ValueError, match="only 0 or 1"):
        validate_energy_data(data)


def test_non_finite_consumption_is_rejected():
    data = valid_data()
    data.loc[0, "consumption"] = float("inf")

    with pytest.raises(ValueError, match="non-finite"):
        validate_energy_data(data)
