import math

import pandas as pd


def estimate_energy_cost(data: pd.DataFrame, tariff_dzd_per_kwh: float) -> pd.DataFrame:
    required = {"building", "occupied", "consumption"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    try:
        tariff = float(tariff_dzd_per_kwh)
    except (TypeError, ValueError) as exc:
        raise ValueError("Tariff must be a finite non-negative number.") from exc

    if not math.isfinite(tariff) or tariff < 0:
        raise ValueError("Tariff must be a finite non-negative number.")

    result = data.copy()
    result["consumption"] = pd.to_numeric(result["consumption"], errors="coerce")
    if result["consumption"].isna().any() or not result["consumption"].map(math.isfinite).all() or (result["consumption"] < 0).any():
        raise ValueError("Consumption must contain finite non-negative numeric values.")

    result["estimated_cost_dzd"] = result["consumption"] * tariff
    return result
