from io import BytesIO

import pandas as pd
import pytest

from src.data.ingestion import load_energy_file


def sample_data():
    return pd.DataFrame(
        {
            "timestamp": ["2026-09-01 09:00:00", "2026-09-01 08:00:00"],
            "building": ["Library", "Administration"],
            "occupied": [1, 1],
            "consumption": [22.5, 18.0],
        }
    )


def test_load_csv_and_sort_rows():
    content = sample_data().to_csv(index=False).encode("utf-8")

    result = load_energy_file("campus.csv", content)

    assert len(result) == 2
    assert result.iloc[0]["building"] == "Administration"
    assert result.iloc[0]["consumption"] == 18.0


def test_load_excel_file():
    buffer = BytesIO()
    sample_data().to_excel(buffer, index=False, engine="openpyxl")

    result = load_energy_file("campus.xlsx", buffer.getvalue())

    assert len(result) == 2
    assert result["building"].nunique() == 2


def test_reject_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_energy_file("campus.json", b"{}")


def test_reject_empty_file():
    with pytest.raises(ValueError, match="empty"):
        load_energy_file("campus.csv", b"")


def test_reject_invalid_dataset():
    data = sample_data().drop(columns=["occupied"])
    content = data.to_csv(index=False).encode("utf-8")

    with pytest.raises(ValueError, match="Missing required columns"):
        load_energy_file("campus.csv", content)



def test_reject_missing_building_name():
    data = sample_data()
    data.loc[0, "building"] = None
    content = data.to_csv(index=False).encode("utf-8")

    with pytest.raises(ValueError, match="building column contains missing"):
        load_energy_file("campus.csv", content)
