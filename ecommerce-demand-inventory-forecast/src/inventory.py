import numpy as np
import pandas as pd


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mae_scale: float | None = None,
    mse_scale: float | None = None,
) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    denom = np.abs(y_true) + np.abs(y_pred)
    smape = np.mean(np.where(denom == 0, 0.0, 2.0 * np.abs(y_true - y_pred) / denom)) * 100.0

    out = {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "sMAPE (%)": round(float(smape), 2),
    }
    if mae_scale is not None and mae_scale > 0:
        out["MASE"] = round(float(mae / mae_scale), 4)
    if mse_scale is not None and mse_scale > 0:
        out["RMSSE"] = round(float(np.sqrt(mse / mse_scale)), 4)
    return out


def compute_naive_scales(train_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sku_id, g in train_df.sort_values("date").groupby("id"):
        y = g["demand"].values.astype(float)
        nz = np.flatnonzero(y > 0)
        y = y[nz[0]:] if len(nz) else y
        d = np.diff(y)
        rows.append({
            "id": sku_id,
            "mae_scale": float(np.mean(np.abs(d))) if len(d) else 1.0,
            "mse_scale": float(np.mean(d ** 2)) if len(d) else 1.0,
        })
    return pd.DataFrame(rows)


def aggregate_forecast_metrics(df: pd.DataFrame, pred_col: str) -> dict:
    out = compute_forecast_metrics(df["demand"].values, df[pred_col].values)
    mase, rmsse = [], []
    for _, g in df.groupby("id"):
        m = compute_forecast_metrics(
            g["demand"].values, g[pred_col].values,
            mae_scale=g["mae_scale"].iloc[0], mse_scale=g["mse_scale"].iloc[0],
        )
        mase.append(m.get("MASE", np.nan))
        rmsse.append(m.get("RMSSE", np.nan))
    out["MASE"] = round(float(np.nanmean(mase)), 4)
    out["RMSSE"] = round(float(np.nanmean(rmsse)), 4)
    return out


COST_PARAMS = {
    "FOODS": {"holding_annual": 0.50, "stockout_frac": 0.35},
    "HOBBIES": {"holding_annual": 0.25, "stockout_frac": 0.35},
    "HOUSEHOLD": {"holding_annual": 0.25, "stockout_frac": 0.35},
}


def simulate_sku_inventory(
    sku_df: pd.DataFrame,
    point_col: str = "pred_hybrid_ensemble",
    quantile_col: str | None = "pred_q90",
    lead_time_days: int | None = None,
    review_period: int = 7,
    k_L: float | None = None,
    k_LR: float | None = None,
    sigma: float | None = None,
) -> pd.DataFrame:
    df = sku_df.sort_values("date").copy().reset_index(drop=True)
    L = int(lead_time_days) if lead_time_days is not None else int(df["sim_lead_time_days"].iloc[0])
    lt_mode = k_L is not None and k_LR is not None and sigma is not None
    point = df[point_col].values.astype(float)
    upper = df[quantile_col].values.astype(float) if (quantile_col and quantile_col in df) else point

    def margin(start: int, end: int, k: float | None) -> float:
        n = max(end - start, 1)
        if lt_mode:
            return max(0.0, k * sigma * np.sqrt(n))
        return max(0.0, (upper[start:end].sum() - point[start:end].sum()) / np.sqrt(n))

    init_window = min(len(df), L + review_period)
    on_hand = float(np.ceil(point[:init_window].sum() + margin(0, init_window, k_LR)))
    pipeline_orders = {}

    records = []
    for day_idx, row in df.iterrows():
        arriving = pipeline_orders.pop(day_idx, 0.0)
        on_hand += arriving

        end_lt = min(len(df), day_idx + L)
        expected_lt_demand = float(point[day_idx:end_lt].sum())
        safety_stock = float(np.ceil(margin(day_idx, end_lt, k_L)))
        reorder_point = np.ceil(expected_lt_demand + safety_stock)

        on_order = sum(pipeline_orders.values())
        inventory_position = on_hand + on_order

        order_placed = 0.0
        if inventory_position <= reorder_point and (day_idx + L) < len(df):
            target_end = min(len(df), day_idx + L + review_period)
            target_stock = np.ceil(point[day_idx:target_end].sum() + margin(day_idx, target_end, k_LR))
            order_placed = max(0.0, target_stock - inventory_position)
            if order_placed > 0:
                pipeline_orders[day_idx + L] = pipeline_orders.get(day_idx + L, 0.0) + order_placed

        actual_demand = float(row["demand"])
        stockout_units = max(0.0, actual_demand - on_hand)
        on_hand = max(0.0, on_hand - actual_demand)

        records.append(
            {
                "date": row["date"],
                "demand": actual_demand,
                "forecast": float(point[day_idx]),
                "upper_quantile": float(upper[day_idx]),
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "order_placed": order_placed,
                "order_arrived": arriving,
                "ending_stock": on_hand,
                "stockout_units": stockout_units,
                "is_stockout_day": int(stockout_units > 0),
            }
        )

    sim_df = pd.DataFrame(records)
    avg_daily_demand = max(df["demand"].mean(), 0.1)
    sim_df["overstock_proxy_units"] = np.maximum(0.0, sim_df["ending_stock"] - 2.0 * avg_daily_demand)

    cat = df["cat_id"].iloc[0] if "cat_id" in df else "HOUSEHOLD"
    params = COST_PARAMS.get(cat, COST_PARAMS["HOUSEHOLD"])
    price = float(df["sell_price"].mean()) if "sell_price" in df else 1.0
    sim_df["holding_cost"] = sim_df["ending_stock"] * price * params["holding_annual"] / 365.0
    sim_df["stockout_cost"] = sim_df["stockout_units"] * price * params["stockout_frac"]
    return sim_df


def evaluate_inventory_policy(
    test_df: pd.DataFrame,
    point_col: str,
    quantile_col: str | None = None,
    k_by_sku: dict | None = None,
) -> dict:
    total_demand = 0.0
    total_stockout_units = 0.0
    total_stockout_days = 0
    total_days = 0
    total_overstock_units = 0.0
    total_avg_stock = 0.0
    total_holding = 0.0
    total_stockout_cost = 0.0

    for sku_id, sku_group in test_df.groupby("id"):
        if k_by_sku is not None:
            kL, kLR, sig = k_by_sku[sku_id]
            sim = simulate_sku_inventory(sku_group, point_col=point_col, quantile_col=None,
                                         k_L=kL, k_LR=kLR, sigma=sig)
        else:
            sim = simulate_sku_inventory(sku_group, point_col=point_col, quantile_col=quantile_col)
        total_demand += sim["demand"].sum()
        total_stockout_units += sim["stockout_units"].sum()
        total_stockout_days += sim["is_stockout_day"].sum()
        total_days += len(sim)
        total_overstock_units += sim["overstock_proxy_units"].mean()
        total_avg_stock += sim["ending_stock"].mean()
        total_holding += sim["holding_cost"].sum()
        total_stockout_cost += sim["stockout_cost"].sum()

    n_sku = max(test_df["id"].nunique(), 1)
    fill_rate = (1.0 - total_stockout_units / max(total_demand, 1.0)) * 100.0
    stockout_day_rate = (total_stockout_days / max(total_days, 1)) * 100.0

    return {
        "Fill Rate (%)": round(fill_rate, 2),
        "Stock-out Days (%)": round(stockout_day_rate, 2),
        "Stock-out Units (Total)": round(total_stockout_units, 1),
        "Overstock Proxy (Avg Units/SKU)": round(total_overstock_units / n_sku, 2),
        "Stoc Mediu (buc./SKU/zi)": round(total_avg_stock / n_sku, 2),
        "Cost Stocare ($)": round(total_holding, 2),
        "Cost Ruptură ($)": round(total_stockout_cost, 2),
        "Cost Total ($)": round(total_holding + total_stockout_cost, 2),
    }
