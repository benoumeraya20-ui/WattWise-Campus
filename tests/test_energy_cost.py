import pandas as pd
import pytest

from src.analytics.energy_cost import estimate_energy_cost


def sample_data():
    return pd.DataFrame({
        "building": ["Library", "Labs", "Library"],
        "occupied": [1, 0, 0],
        "consumption": [10.0, 20.0, 5.0],
    })


def test_estimates_cost_per_reading():
    result = estimate_energy_cost(sample_data(), 5)

    assert result["estimated_cost_dzd"].tolist() == [50.0, 100.0, 25.0]


def test_zero_tariff_produces_zero_cost():
    result = estimate_energy_cost(sample_data(), 0)

    assert result["estimated_cost_dzd"].sum() == 0


@pytest.mark.parametrize("tariff", [-1, float("inf"), float("nan"), "invalid"])
def test_rejects_invalid_tariff(tariff):
    with pytest.raises(ValueError, match="Tariff"):
        estimate_energy_cost(sample_data(), tariff)


def test_rejects_negative_consumption():
    data = sample_data()
    data.loc[0, "consumption"] = -1

    with pytest.raises(ValueError, match="Consumption"):
        estimate_energy_cost(data, 5)


def test_requires_expected_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        estimate_energy_cost(pd.DataFrame({"building": []}), 5)
