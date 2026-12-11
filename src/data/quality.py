import pandas as pd


def analyze_data_quality(data: pd.DataFrame) -> dict:
    required = {"timestamp", "building", "occupied", "consumption"}
    missing_columns = sorted(required.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    if data.empty:
        return {
            "readings": 0,
            "buildings": 0,
            "duplicate_readings": 0,
            "hourly_gaps": 0,
            "start": None,
            "end": None,
            "hours_covered": 0,
        }

    ordered = data.sort_values(["building", "timestamp"]).copy()
    duplicate_readings = int(ordered.duplicated(["building", "timestamp"]).sum())
    hourly_gaps = 0

    for _, group in ordered.groupby("building"):
        timestamps = pd.to_datetime(group["timestamp"]).drop_duplicates().sort_values()
        if len(timestamps) > 1:
            gaps = timestamps.diff().dropna()
            hourly_gaps += int((gaps > pd.Timedelta(hours=1)).sum())

    start = pd.to_datetime(data["timestamp"]).min()
    end = pd.to_datetime(data["timestamp"]).max()

    return {
        "readings": int(len(data)),
        "buildings": int(data["building"].nunique()),
        "duplicate_readings": duplicate_readings,
        "hourly_gaps": hourly_gaps,
        "start": start,
        "end": end,
        "hours_covered": int((end - start).total_seconds() // 3600) + 1,
    }
