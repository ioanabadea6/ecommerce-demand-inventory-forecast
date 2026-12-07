import numpy as np
import pandas as pd


def create_features(df: pd.DataFrame, horizon: int = 28) -> pd.DataFrame:
    data = df.sort_values(["id", "date"]).copy()

    for col in ["id", "dept_id", "cat_id", "demand_profile"]:
        data[f"{col}_code"] = data[col].astype("category").cat.codes

    data["price_ratio_mean"] = data["sell_price"] / data.groupby("id")["sell_price"].transform("mean")
    data["price_diff_7d"] = data.groupby("id")["sell_price"].diff(7).fillna(0.0)

    data["effective_price"] = data["sell_price"] * (1.0 - data["sim_promo_discount"])

    data["day_of_month"] = data["date"].dt.day
    data["week_of_year"] = data["date"].dt.isocalendar().week.astype(int)

    lags = [horizon, horizon + 7, horizon + 14, horizon + 28]
    for lag in lags:
        data[f"demand_lag_{lag}"] = data.groupby("id")["demand"].shift(lag)

    shifted_demand = data.groupby("id")["demand"].shift(horizon)
    for win in [7, 14, 28]:
        data[f"rolling_mean_{win}"] = (
            shifted_demand.groupby(data["id"]).transform(lambda s: s.rolling(win, min_periods=1).mean())
        )
        data[f"rolling_std_{win}"] = (
            shifted_demand.groupby(data["id"]).transform(lambda s: s.rolling(win, min_periods=1).std()).fillna(0.0)
        )
        data[f"rolling_zero_rate_{win}"] = (
            shifted_demand.groupby(data["id"]).transform(lambda s: (s == 0).rolling(win, min_periods=1).mean())
        )

    data = data.dropna(subset=[f"demand_lag_{horizon + 28}"]).reset_index(drop=True)
    return data


BASE_FEATURE_COLS = [
    "id_code",
    "dept_id_code",
    "cat_id_code",
    "demand_profile_code",
    "wday",
    "month",
    "day_of_month",
    "week_of_year",
    "is_holiday",
    "is_weekend",
    "sell_price",
    "effective_price",
    "price_ratio_mean",
    "price_diff_7d",
    "sim_promo_active",
    "sim_promo_discount",
    "adi",
    "cv2",
    "demand_lag_28",
    "demand_lag_35",
    "demand_lag_42",
    "demand_lag_56",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_zero_rate_7",
    "rolling_mean_14",
    "rolling_std_14",
    "rolling_zero_rate_14",
    "rolling_mean_28",
    "rolling_std_28",
    "rolling_zero_rate_28",
]