import numpy as np
import pandas as pd

REQUIRED_ENERGY_COLUMNS = ("timestamp", "building", "occupied", "consumption")


def validate_energy_data(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    missing = [column for column in REQUIRED_ENERGY_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    result = data.loc[:, list(REQUIRED_ENERGY_COLUMNS)].copy()
    if result["building"].isna().any():
        raise ValueError("The building column contains missing or empty values.")

    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
    result["building"] = result["building"].astype(str).str.strip()
    result["consumption"] = pd.to_numeric(result["consumption"], errors="coerce")
    result["occupied"] = pd.to_numeric(result["occupied"], errors="coerce")

    if result["timestamp"].isna().any():
        raise ValueError("The timestamp column contains missing or invalid values.")
    if result["building"].isna().any() or result["building"].astype(str).str.strip().eq("").any():
        raise ValueError("The building column contains missing or empty values.")
    if result["consumption"].isna().any() or not np.isfinite(result["consumption"]).all():
        raise ValueError("The consumption column contains missing, non-numeric, or non-finite values.")
    if (result["consumption"] < 0).any():
        raise ValueError("Energy consumption cannot be negative.")
    if result["occupied"].isna().any() or not result["occupied"].isin([0, 1]).all():
        raise ValueError("The occupied column must contain only 0 or 1 values.")

    return result.reset_index(drop=True)
