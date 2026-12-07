import os
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = str(PROJECT_ROOT / "data" / "raw")
PROCESSED_DIR = str(PROJECT_ROOT / "data" / "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


def classify_demand(series: pd.Series) -> tuple[float, float, str]:
    non_zero_idx = np.flatnonzero(series.values > 0)
    if len(non_zero_idx) < 2:
        return np.nan, np.nan, "Intermittent"

    active_series = series.values[non_zero_idx[0] :]
    n_days = len(active_series)
    n_sales_days = np.sum(active_series > 0)

    adi = n_days / max(n_sales_days, 1)
    mean_val = np.mean(active_series)
    std_val = np.std(active_series, ddof=1)
    cv2 = (std_val / mean_val) ** 2 if mean_val > 0 else 0.0

    if adi < 1.32 and cv2 < 0.49:
        profile = "Smooth"
    elif adi >= 1.32 and cv2 < 0.49:
        profile = "Intermittent"
    elif adi < 1.32 and cv2 >= 0.49:
        profile = "Erratic"
    else:
        profile = "Lumpy"
    return round(adi, 3), round(cv2, 3), profile


def build_ecommerce_dataset(
    store_id: str = "CA_1",
    n_per_category: int = 20,
    n_days: int = 730,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)

    sales_file = (
        "sales_train_evaluation.csv"
        if os.path.exists(f"{RAW_DIR}/sales_train_evaluation.csv")
        else "sales_train_validation.csv"
    )
    print(f"Încărcare date brute din {RAW_DIR}/{sales_file}...")
    sales = pd.read_csv(f"{RAW_DIR}/{sales_file}")
    calendar = pd.read_csv(f"{RAW_DIR}/calendar.csv")
    prices = pd.read_csv(f"{RAW_DIR}/sell_prices.csv")

    sales_store = sales[sales["store_id"] == store_id].copy()
    day_cols = [c for c in sales_store.columns if c.startswith("d_")][-n_days:]

    sales_store["non_zero_rate"] = (sales_store[day_cols] > 0).mean(axis=1)
    eligible = sales_store[sales_store["non_zero_rate"] >= 0.15]

    sampled_dfs = []
    for cat in ["FOODS", "HOBBIES", "HOUSEHOLD"]:
        cat_df = eligible[eligible["cat_id"] == cat]
        sampled_dfs.append(cat_df.sample(n=n_per_category, random_state=seed))
    subset = pd.concat(sampled_dfs, ignore_index=True)

    meta_records = []
    for _, row in subset.iterrows():
        adi, cv2, profile = classify_demand(row[day_cols])
        meta_records.append(
            {
                "id": row["id"],
                "item_id": row["item_id"],
                "dept_id": row["dept_id"],
                "cat_id": row["cat_id"],
                "store_id": row["store_id"],
                "adi": adi,
                "cv2": cv2,
                "demand_profile": profile,
            }
        )
    sku_meta = pd.DataFrame(meta_records)
    sku_meta.to_csv(f"{PROCESSED_DIR}/sku_metadata.csv", index=False)

    id_vars = ["id", "item_id", "dept_id", "cat_id", "store_id"]
    df_long = subset.melt(
        id_vars=id_vars,
        value_vars=day_cols,
        var_name="d",
        value_name="demand",
    )

    cal_cols = ["d", "date", "wm_yr_wk", "wday", "month", "year", "event_name_1", "event_type_1"]
    df_long = df_long.merge(calendar[cal_cols], on="d", how="left")
    df_long = df_long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    df_long["date"] = pd.to_datetime(df_long["date"])
    df_long = df_long.sort_values(["id", "date"]).reset_index(drop=True)
    df_long["sell_price"] = df_long.groupby("id")["sell_price"].ffill().bfill()
    df_long["is_holiday"] = df_long["event_name_1"].notna().astype(int)
    df_long["is_weekend"] = df_long["wday"].isin([1, 2]).astype(int)

    df_long["sim_promo_active"] = 0
    df_long["sim_promo_discount"] = 0.0
    promo_mask = (df_long["is_holiday"] == 1) | (rng.random(len(df_long)) < 0.12)
    df_long.loc[promo_mask, "sim_promo_active"] = 1
    df_long.loc[promo_mask, "sim_promo_discount"] = rng.choice(
        [0.10, 0.15, 0.25], size=promo_mask.sum()
    )

    lead_time_map = {"FOODS": 2, "HOUSEHOLD": 4, "HOBBIES": 5}
    df_long["sim_lead_time_days"] = df_long["cat_id"].map(lead_time_map)

    df_long = df_long.merge(sku_meta[["id", "adi", "cv2", "demand_profile"]], on="id", how="left")

    output_path = f"{PROCESSED_DIR}/ecommerce_m5_subset.parquet"
    df_long.to_parquet(output_path, index=False)
    print(f"Dataset salvat cu succes: {output_path} ({len(df_long):,} rânduri)")
    print("\nDistribuția profilelor de cerere pe cele 60 SKU-uri:")
    print(sku_meta.groupby(["cat_id", "demand_profile"]).size())


if __name__ == "__main__":
    build_ecommerce_dataset()