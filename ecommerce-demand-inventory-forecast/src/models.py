import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet

warnings.filterwarnings("ignore")
import logging
from multiprocessing import Pool

logging.getLogger("cmdstanpy").disabled = True
logging.getLogger("prophet").setLevel(logging.ERROR)

PROPHET_EXOG = ["sell_price", "is_holiday", "sim_promo_active"]


def predict_naive(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    preds = []
    for sku_id, group in test_df.groupby("id", sort=False):
        hist = train_df[train_df["id"] == sku_id].sort_values("date")["demand"].values
        last_val = float(hist[-1]) if len(hist) > 0 else 0.0
        preds.append(pd.Series(np.repeat(last_val, len(group)), index=group.index))
    return pd.concat(preds).sort_index().values


def predict_seasonal_naive(train_df: pd.DataFrame, test_df: pd.DataFrame, season_len: int = 7) -> np.ndarray:
    preds = []
    for sku_id, group in test_df.groupby("id", sort=False):
        hist = train_df[train_df["id"] == sku_id].sort_values("date")["demand"].values
        last_season = hist[-season_len:] if len(hist) >= season_len else np.repeat(np.mean(hist), season_len)
        n_test = len(group)
        sku_pred = np.tile(last_season, int(np.ceil(n_test / season_len)))[:n_test]
        preds.append(pd.Series(sku_pred, index=group.index))
    return pd.concat(preds).sort_index().values


def predict_auto_arima(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    candidate_orders = [(1, 0, 1), (2, 0, 1), (1, 1, 1), (2, 1, 2), (0, 1, 1)]
    preds = []

    for sku_id, group in test_df.groupby("id", sort=False):
        hist = train_df[train_df["id"] == sku_id].sort_values("date")["demand"].values[-180:]
        n_test = len(group)

        best_aic = np.inf
        best_fit = None
        for order in candidate_orders:
            try:
                fit = ARIMA(hist, order=order).fit()
                if fit.aic < best_aic:
                    best_aic = fit.aic
                    best_fit = fit
            except Exception:
                continue

        if best_fit is not None:
            sku_pred = np.clip(best_fit.forecast(steps=n_test), 0, None)
        else:
            sku_pred = np.repeat(np.mean(hist[-28:]), n_test)

        preds.append(pd.Series(sku_pred, index=group.index))
    return pd.concat(preds).sort_index().values


def _fit_prophet_block(args):
    sku_id, hist, fut = args
    logging.getLogger("cmdstanpy").disabled = True
    try:
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
        )
        for col in PROPHET_EXOG:
            model.add_regressor(col)
        model.fit(hist.rename(columns={"date": "ds", "demand": "y"}))
        pred = np.clip(model.predict(fut.rename(columns={"date": "ds"}))["yhat"].values, 0, None)
    except Exception:
        pred = np.repeat(float(hist["demand"].tail(28).mean()), len(fut))
    return pd.DataFrame({"id": sku_id, "date": fut["date"].values, "prophet_structural": pred})


def prophet_out_of_sample_blocks(
    raw_df: pd.DataFrame,
    anchor: pd.Timestamp,
    horizon: int = 28,
    min_history_days: int = 180,
    n_jobs: int = 4,
) -> pd.DataFrame:
    raw_df = raw_df.sort_values(["id", "date"])
    jobs = []
    k = 0
    while True:
        b_start = anchor + pd.Timedelta(days=horizon * k)
        if (b_start - raw_df["date"].min()).days < min_history_days:
            break
        b_end = b_start + pd.Timedelta(days=horizon)
        for sku_id, g in raw_df.groupby("id"):
            hist = g.loc[g["date"] < b_start, ["date", "demand"] + PROPHET_EXOG]
            fut = g.loc[(g["date"] >= b_start) & (g["date"] < b_end), ["date"] + PROPHET_EXOG]
            if len(fut):
                jobs.append((sku_id, hist, fut))
        k -= 1
    if n_jobs > 1:
        with Pool(n_jobs) as pool:
            results = pool.map(_fit_prophet_block, jobs, chunksize=20)
    else:
        results = [_fit_prophet_block(j) for j in jobs]
    return pd.concat(results, ignore_index=True)


def predict_ml_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    tr = train_df
    te = test_df
    results = pd.DataFrame(index=te.index)
    results["pred_lgbm_regime"] = 0.0

    regimes = {
        "regular": (["Smooth", "Erratic"], "poisson"),
        "sparse": (["Intermittent", "Lumpy"], "tweedie"),
    }
    for _, (profiles, objective) in regimes.items():
        tr_mask = tr["demand_profile"].isin(profiles)
        te_mask = te["demand_profile"].isin(profiles)
        if te_mask.sum() == 0:
            continue
        if tr_mask.sum() < 50:
            tr_mask = pd.Series(True, index=tr.index)

        params = {
            "objective": objective,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "n_estimators": 350,
            "random_state": 42,
            "verbose": -1,
        }
        if objective == "tweedie":
            params["tweedie_variance_power"] = 1.3

        lgbm_model = lgb.LGBMRegressor(**params)
        lgbm_model.fit(tr.loc[tr_mask, feature_cols], tr.loc[tr_mask, "demand"])
        results.loc[te_mask, "pred_lgbm_regime"] = np.clip(
            lgbm_model.predict(te.loc[te_mask, feature_cols]), 0, None
        )

    hgb_model = HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        random_state=42,
    )
    hgb_model.fit(tr[feature_cols], tr["demand"])
    results["pred_hgb_poisson"] = np.clip(hgb_model.predict(te[feature_cols]), 0, None)
    return results


def fit_ensemble_weights(
    val_df: pd.DataFrame,
    member_cols: list[str],
    step: float = 0.05,
) -> dict:
    y = val_df["demand"].values
    P = val_df[member_cols].values
    n = len(member_cols)
    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)

    best_w, best_mae = None, np.inf

    def rec(prefix, remaining):
        nonlocal best_w, best_mae
        if len(prefix) == n - 1:
            w = np.array(prefix + [round(remaining, 4)])
            mae = np.mean(np.abs(y - P @ w))
            if mae < best_mae - 1e-12:
                best_mae, best_w = mae, w
            return
        for g in grid:
            if g > remaining + 1e-9:
                break
            rec(prefix + [g], remaining - g)

    rec([], 1.0)
    return {c: float(w) for c, w in zip(member_cols, best_w)}


def apply_ensemble(df: pd.DataFrame, weights: dict) -> np.ndarray:
    return np.clip(sum(w * df[c].values for c, w in weights.items()), 0, None)


def compute_sku_scale(train_df: pd.DataFrame, window: int = 56) -> pd.Series:
    scale = (
        train_df.sort_values("date")
        .groupby("id")["demand"]
        .apply(lambda s: s.tail(window).std(ddof=1))
        .fillna(0.0)
    )
    return scale.clip(lower=0.25)


def fit_conformal_multipliers(
    val_df: pd.DataFrame,
    point_col: str,
    sigma: pd.Series,
    levels=(0.80, 0.90, 0.95),
) -> dict:
    sigma = np.asarray(sigma, dtype=float)
    score = (val_df["demand"].values - val_df[point_col].values) / sigma
    n = len(score)
    out = {}
    for q in levels:
        level = min(1.0, np.ceil((n + 1) * q) / n)
        out[q] = float(np.quantile(score, level, method="higher"))
    return out


def apply_conformal(df: pd.DataFrame, point_col: str, scale: pd.Series, k: float) -> np.ndarray:
    sigma = df["id"].map(scale).values
    return np.clip(df[point_col].values + k * sigma, 0, None)


REGIME_OF_PROFILE = {"Smooth": "regular", "Erratic": "regular", "Intermittent": "sparse", "Lumpy": "sparse"}


def predict_tsb(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    alpha: float = 0.1,
    beta: float = 0.1,
    history_days: int = 365,
) -> np.ndarray:
    preds = []
    for sku_id, group in test_df.groupby("id", sort=False):
        y = train_df.loc[train_df["id"] == sku_id].sort_values("date")["demand"].values[-history_days:]
        nz = y[y > 0]
        if len(nz) == 0:
            preds.append(pd.Series(0.0, index=group.index))
            continue
        z = float(nz[0])
        p = float((y > 0).mean())
        for v in y:
            if v > 0:
                p = p + beta * (1.0 - p)
                z = z + alpha * (v - z)
            else:
                p = p + beta * (0.0 - p)
        preds.append(pd.Series(p * z, index=group.index))
    return pd.concat(preds).sort_index().values


def fit_class_weights(cal_df: pd.DataFrame, member_cols: list[str], step: float = 0.05) -> dict:
    regimes = cal_df["demand_profile"].map(REGIME_OF_PROFILE)
    out = {}
    for reg in ["regular", "sparse"]:
        part = cal_df[regimes == reg]
        out[reg] = fit_ensemble_weights(part if len(part) else cal_df, member_cols, step)
    return out


def apply_class_ensemble(df: pd.DataFrame, class_weights: dict) -> np.ndarray:
    regimes = df["demand_profile"].map(REGIME_OF_PROFILE).values
    out = np.zeros(len(df))
    for reg, w in class_weights.items():
        mask = regimes == reg
        if mask.any():
            out[mask] = apply_ensemble(df.loc[mask], w)
    return out


def leadtime_scores(
    cal_df: pd.DataFrame,
    point_col: str,
    review_period: int = 7,
    horizon: int = 28,
) -> pd.DataFrame:
    rows = []
    for (sku_id, w_start), g in cal_df.groupby(["id", "window_start"]):
        g = g.sort_values("date")
        y = g["demand"].values.astype(float)
        p = g[point_col].values.astype(float)
        sigma = float(g["sigma_sku"].iloc[0])
        L = int(g["sim_lead_time_days"].iloc[0])
        reg = REGIME_OF_PROFILE.get(g["demand_profile"].iloc[0], "sparse")
        cat = g["cat_id"].iloc[0]
        cy, cp = np.concatenate([[0], np.cumsum(y)]), np.concatenate([[0], np.cumsum(p)])
        for kind, n in [("L", L), ("LR", L + review_period)]:
            if n > len(y):
                continue
            s = ((cy[n:] - cy[:-n]) - (cp[n:] - cp[:-n])) / (sigma * np.sqrt(n))
            rows.append(pd.DataFrame({"regime": reg, "cat_id": cat, "kind": kind, "score": s}))
    return pd.concat(rows, ignore_index=True)


def conformal_quantile(scores: np.ndarray, q: float) -> float:
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * q) / n)
    return float(np.quantile(scores, level, method="higher"))


def fit_leadtime_conformal(scores: pd.DataFrame, levels) -> dict:
    out = {}
    for (reg, kind), g in scores.groupby(["regime", "kind"]):
        for q in levels:
            out[(reg, kind, q)] = conformal_quantile(g["score"].values, q)
    return out
