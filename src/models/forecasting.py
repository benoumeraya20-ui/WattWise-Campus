import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET_COLUMN = "consumption"
FEATURE_COLUMNS = (
    "hour",
    "day_of_week",
    "day_of_year",
    "month",
    "is_weekend",
    "occupied",
    "building_code",
)


def prepare_forecasting_features(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    required = {"timestamp", "building", "occupied", TARGET_COLUMN}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if data.empty:
        raise ValueError("Cannot train a forecasting model on an empty dataset.")

    frame = data.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    if frame["timestamp"].isna().any():
        raise ValueError("Forecasting data contains invalid timestamps.")

    buildings = sorted(frame["building"].astype(str).unique())
    building_codes = {name: index for index, name in enumerate(buildings)}
    frame["building_code"] = frame["building"].astype(str).map(building_codes)
    frame["hour"] = frame["timestamp"].dt.hour
    frame["day_of_week"] = frame["timestamp"].dt.day_of_week
    frame["day_of_year"] = frame["timestamp"].dt.day_of_year
    frame["month"] = frame["timestamp"].dt.month
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)
    frame["occupied"] = pd.to_numeric(frame["occupied"], errors="coerce")
    frame[TARGET_COLUMN] = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")

    frame = frame.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN])
    if frame.empty:
        raise ValueError("No valid rows remain after preparing forecasting features.")
    return frame, building_codes


def evaluate_forecaster(data: pd.DataFrame, test_fraction: float = 0.2) -> dict:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    frame, _ = prepare_forecasting_features(data)
    unique_times = np.sort(frame["timestamp"].unique())
    if len(unique_times) < 5:
        raise ValueError("At least five distinct timestamps are required for chronological evaluation.")

    split_index = int(len(unique_times) * (1 - test_fraction))
    split_index = min(max(split_index, 1), len(unique_times) - 1)
    cutoff = pd.Timestamp(unique_times[split_index])
    train = frame[frame["timestamp"] < cutoff]
    test = frame[frame["timestamp"] >= cutoff]

    if train.empty or test.empty:
        raise ValueError("Not enough observations for a chronological train/test split.")

    model = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train[list(FEATURE_COLUMNS)], train[TARGET_COLUMN])
    predictions = model.predict(test[list(FEATURE_COLUMNS)])
    actual = test[TARGET_COLUMN].to_numpy()

    return {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
        "r2": float(r2_score(actual, predictions)) if len(actual) > 1 else float("nan"),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "cutoff": cutoff,
        "actual": actual,
        "predicted": predictions,
        "test_timestamps": test["timestamp"].to_numpy(),
    }


def train_forecaster(data: pd.DataFrame) -> tuple[RandomForestRegressor, dict[str, int]]:
    frame, building_codes = prepare_forecasting_features(data)
    model = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(frame[list(FEATURE_COLUMNS)], frame[TARGET_COLUMN])
    return model, building_codes


def build_future_features(
    timestamps: pd.DatetimeIndex,
    building: str,
    building_codes: dict[str, int],
) -> pd.DataFrame:
    if building not in building_codes:
        raise ValueError(f"Unknown building: {building}")

    frame = pd.DataFrame({"timestamp": timestamps})
    frame["hour"] = frame["timestamp"].dt.hour
    frame["day_of_week"] = frame["timestamp"].dt.day_of_week
    frame["day_of_year"] = frame["timestamp"].dt.day_of_year
    frame["month"] = frame["timestamp"].dt.month
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)
    frame["occupied"] = (
        (frame["day_of_week"] < 5)
        & (frame["hour"] >= 8)
        & (frame["hour"] < 18)
    ).astype(int)
    frame["building_code"] = building_codes[building]
    return frame[list(FEATURE_COLUMNS)]
