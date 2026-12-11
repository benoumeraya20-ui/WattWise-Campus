import pandas as pd

from src.analytics.recommendations import generate_recommendations


def sample_data():
    return pd.DataFrame(
        {
            "building": ["Library"] * 4 + ["Labs"] * 4,
            "occupied": [1, 1, 0, 0] * 2,
            "consumption": [40, 42, 30, 28, 50, 52, 45, 43],
        }
    )


def test_recommendations_use_data_and_anomaly_count():
    recommendations = generate_recommendations(sample_data(), anomaly_count=3)

    titles = [item["title"] for item in recommendations]
    assert any("unusual readings" in title for title in titles)
    assert any("off-hours" in title.lower() for title in titles)
    assert any("Audit off-hours load" in title for title in titles)


def test_recommendations_handle_empty_data():
    recommendations = generate_recommendations(sample_data().iloc[0:0])

    assert len(recommendations) == 1
    assert recommendations[0]["priority"] == "Next step"


def test_recommendations_handle_missing_occupancy_state():
    data = sample_data()
    data["occupied"] = 1

    recommendations = generate_recommendations(data)

    assert any("Collect both occupied" in item["title"] for item in recommendations)


def test_recommendations_require_expected_columns():
    try:
        generate_recommendations(pd.DataFrame({"building": []}))
    except ValueError as exc:
        assert "Missing required columns" in str(exc)
    else:
        raise AssertionError("Expected missing-column validation to fail.")
