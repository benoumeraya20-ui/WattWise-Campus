import pandas as pd


def generate_recommendations(data: pd.DataFrame, anomaly_count: int = 0) -> list[dict]:
    required = {"building", "occupied", "consumption"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    recommendations = []
    if data.empty:
        return [{
            "icon": "database",
            "title": "Upload energy readings",
            "evidence": "No readings are available for the current selection.",
            "priority": "Next step",
            "color": "#059669",
            "background": "#E6F7F0",
        }]

    frame = data.copy()
    frame["occupied"] = pd.to_numeric(frame["occupied"], errors="coerce")
    frame["consumption"] = pd.to_numeric(frame["consumption"], errors="coerce")
    frame = frame.dropna(subset=["occupied", "consumption"])

    occupied_mean = frame.loc[frame["occupied"] == 1, "consumption"].mean()
    off_hours_mean = frame.loc[frame["occupied"] == 0, "consumption"].mean()

    if pd.notna(occupied_mean) and occupied_mean > 0 and pd.notna(off_hours_mean):
        ratio = float(off_hours_mean / occupied_mean * 100)
        if ratio >= 50:
            recommendations.append({
                "icon": "plug",
                "title": "Investigate high off-hours energy use",
                "evidence": f"Average unoccupied-hour consumption is {ratio:.1f}% of the occupied-hour average.",
                "priority": "High",
                "color": "#DC2626",
                "background": "#FDECEC",
            })
        else:
            recommendations.append({
                "icon": "check-circle",
                "title": "Off-hours consumption is comparatively lower",
                "evidence": f"Average unoccupied-hour consumption is {ratio:.1f}% of the occupied-hour average. Continue monitoring this baseline.",
                "priority": "Monitor",
                "color": "#059669",
                "background": "#E6F7F0",
            })
    else:
        recommendations.append({
            "icon": "clock",
            "title": "Collect both occupied and unoccupied readings",
            "evidence": "The selected data do not contain enough observations in both operating states to compare their average loads.",
            "priority": "Next step",
            "color": "#D97706",
            "background": "#FEF3DC",
        })

    if anomaly_count > 0:
        recommendations.append({
            "icon": "alert",
            "title": "Review detected unusual readings",
            "evidence": f"{int(anomaly_count)} unusual readings were flagged. Verify meter records and equipment schedules before taking action.",
            "priority": "High",
            "color": "#DC2626",
            "background": "#FDECEC",
        })
    else:
        recommendations.append({
            "icon": "shield-check",
            "title": "Continue anomaly monitoring",
            "evidence": "No unusual readings were flagged in the current selection. This does not guarantee that all faults are absent.",
            "priority": "Monitor",
            "color": "#2563EB",
            "background": "#EAF1FF",
        })

    building_loads = (
        frame.groupby(["building", "occupied"])["consumption"]
        .mean()
        .unstack()
    )
    if 0 in building_loads.columns and 1 in building_loads.columns:
        ratios = (building_loads[0] / building_loads[1].replace(0, float("nan")) * 100).dropna()
        if not ratios.empty:
            building = str(ratios.idxmax())
            recommendations.append({
                "icon": "building",
                "title": f"Audit off-hours load in {building}",
                "evidence": f"This building has the highest off-hours-to-occupied average ratio ({ratios.max():.1f}%) among buildings with both states recorded.",
                "priority": "Medium",
                "color": "#D97706",
                "background": "#FEF3DC",
            })

    recommendations.append({
        "icon": "meter",
        "title": "Validate the prototype with real meter data",
        "evidence": "The current demo dataset is synthetic. Confirm model performance and operational recommendations with authorized campus measurements.",
        "priority": "Next step",
        "color": "#059669",
        "background": "#E6F7F0",
    })
    return recommendations
