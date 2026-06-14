import pandas as pd
from src.data_pipeline import clean_ecom_data, merge_ip_country


def test_merge_ip_country_matches_range():
    df = pd.DataFrame(
        {
            "ip_address": [16777216, 16777490, 16777727, 999999999],
            "user_id": [1, 2, 3, 4],
            "signup_time": ["2020-01-01 00:00:00"] * 4,
            "purchase_time": ["2020-01-02 00:00:00"] * 4,
            "purchase_value": [10, 20, 30, 40],
            "device_id": ["d1", "d2", "d3", "d4"],
            "source": ["Ads", "SEO", "SEO", "Ads"],
            "browser": ["Chrome", "Firefox", "Safari", "Edge"],
            "sex": ["M", "F", "M", "F"],
            "age": [25, 30, 40, 50],
            "class": [0, 0, 1, 0],
        }
    )
    ip_map = pd.DataFrame(
        {
            "lower_bound_ip_address": [16777216, 16777472],
            "upper_bound_ip_address": [16777471, 16777727],
            "country": ["Australia", "China"],
        }
    )

    countries = merge_ip_country(df, ip_map)
    assert countries.tolist() == ["Australia", "China", "China", "Unknown"]


def test_clean_ecom_data_preserves_required_columns():
    df = pd.DataFrame(
        {
            "user_id": [1],
            "signup_time": ["2020-01-01 00:00:00"],
            "purchase_time": ["2020-01-02 00:00:00"],
            "purchase_value": [100.0],
            "device_id": ["d1"],
            "source": ["SEO"],
            "browser": ["Chrome"],
            "sex": ["M"],
            "age": [30],
            "ip_address": [16777216],
            "class": [0],
        }
    )
    ip_map = pd.DataFrame(
        {
            "lower_bound_ip_address": [16777216],
            "upper_bound_ip_address": [16777471],
            "country": ["Australia"],
        }
    )

    cleaned = clean_ecom_data(df, ip_map)
    expected_columns = {
        "user_id",
        "device_id",
        "source",
        "browser",
        "sex",
        "age",
        "purchase_value",
        "ip_address",
        "country",
        "purchase_hour",
        "day_of_week",
        "time_since_signup_hours",
        "user_tx_count",
        "user_avg_value",
        "user_max_value",
        "user_tx_count_7d",
        "user_tx_velocity",
        "device_user_count",
        "high_value_purchase",
        "is_new_user",
        "class",
    }
    assert set(cleaned.columns) == expected_columns
    assert cleaned.loc[0, "country"] == "Australia"
