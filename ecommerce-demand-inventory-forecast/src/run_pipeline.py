import json
from pathlib import Path
import numpy as np
import pandas as pd

from preprocessing import build_ecommerce_dataset
from features import create_features, BASE_FEATURE_COLS
from models import (
    predict_naive,
    predict_seasonal_naive,
    predict_auto_arima,
    prophet_out_of_sample_blocks,
    predict_ml_models,
    fit_ensemble_weights,
    apply_ensemble,
    compute_sku_scale,
    fit_conformal_multipliers,
    apply_conformal,
    predict_tsb,
    fit_class_weights,
    apply_class_ensemble,
    leadtime_scores,
    fit_leadtime_conformal,
    REGIME_OF_PROFILE,
)
from inventory import (
    compute_naive_scales,
    aggregate_forecast_metrics,
    evaluate_inventory_policy,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

HORIZON = 28
LEVELS = (0.80, 0.90, 0.95)
SL_GRID = (0.80, 0.85, 0.90, 0.95, 0.975, 0.99)
N_CAL_WINDOWS = 3
N_EVAL_WINDOWS = 4
FEATURE_COLS = BASE_FEATURE_COLS + ["prophet_structural"]
ENSEMBLE_MEMBERS = [
    "pred_auto_arima",
    "pred_prophet",
    "pred_lgbm_regime",
    "pred_hgb_poisson",
    "pred_seasonal_naive",
]
IA_MEMBERS = ENSEMBLE_MEMBERS + ["pred_tsb"]
MODEL_MAP = {
    "1. Naive (Baseline)": "pred_naive",
    "2. Seasonal Naive (Baseline)": "pred_seasonal_naive",
    "3. ARIMA per SKU, selecție AIC (Baseline)": "pred_auto_arima",
    "4. TSB / Croston intermitent (Baseline)": "pred_tsb",
    "5. Prophet Structural (Etapa 1)": "pred_prophet",
    "6. Regime-LightGBM Poisson/Tweedie (Etapa 2)": "pred_lgbm_regime",
    "7. HistGBM Poisson (Etapa 2)": "pred_hgb_poisson",
    "8. Two-Stage Hybrid (ponderi globale)": "pred_hybrid_ensemble",
    "9. IA-Hybrid: Two-Stage pe clase de cerere (Propus)": "pred_ia_hybrid",
}
DECISION_MODELS = {
    "ARIMA (Baseline)": "pred_auto_arima",
    "TSB / Croston (Baseline)": "pred_tsb",
    "Regime-LightGBM (Etapa 2)": "pred_lgbm_regime",
    "Two-Stage Hybrid (ponderi globale)": "pred_hybrid_ensemble",
    "IA-Hybrid (Propus)": "pred_ia_hybrid",
}


def run_window(df_feat: pd.DataFrame, w_start: pd.Timestamp) -> pd.DataFrame:
    w_end = w_start + pd.Timedelta(days=HORIZON)
    inner = df_feat[df_feat["date"] < w_start]
    part = df_feat[(df_feat["date"] >= w_start) & (df_feat["date"] < w_end)].copy()
    part["pred_naive"] = predict_naive(inner, part)
    part["pred_seasonal_naive"] = predict_seasonal_naive(inner, part)
    part["pred_auto_arima"] = predict_auto_arima(inner, part)
    part["pred_tsb"] = predict_tsb(inner, part)
    part["pred_prophet"] = part["prophet_structural"].values  # Etapa 1, out-of-sample
    ml = predict_ml_models(inner, part, FEATURE_COLS)
    for c in ml.columns:
        part[c] = ml[c]
    part["sigma_sku"] = part["id"].map(compute_sku_scale(inner))
    part["window_start"] = w_start
    return part


def calibrate_and_apply(cal_df: pd.DataFrame, target: pd.DataFrame):
    cal_df = cal_df.copy()
    target = target.copy()
    weights = fit_ensemble_weights(cal_df, ENSEMBLE_MEMBERS)
    cal_df["pred_hybrid_ensemble"] = apply_ensemble(cal_df, weights)
    target["pred_hybrid_ensemble"] = apply_ensemble(target, weights)

    class_weights = fit_class_weights(cal_df, IA_MEMBERS)
    cal_df["pred_ia_hybrid"] = apply_class_ensemble(cal_df, class_weights)
    target["pred_ia_hybrid"] = apply_class_ensemble(target, class_weights)

    sigma_target = target.groupby("id")["sigma_sku"].first()
    conformal_k = {}
    for col in MODEL_MAP.values():
        conformal_k[col] = fit_conformal_multipliers(cal_df, col, cal_df["sigma_sku"], sorted(set(LEVELS) | set(SL_GRID)))
        for q, k in conformal_k[col].items():
            target[f"{col}_q{round(q * 1000) / 10:g}".replace(".", "_")] = apply_conformal(target, col, sigma_target, k)

    decision = {}
    for name, col in DECISION_MODELS.items():
        k_lt = fit_leadtime_conformal(leadtime_scores(cal_df, col), SL_GRID)
        best_sl = choose_cost_optimal_sl(cal_df, col, k_lt)
        decision[col] = {"k_lt": k_lt, "sl_by_cat": best_sl}
    return target, weights, class_weights, conformal_k, decision


def k_map_for(df: pd.DataFrame, k_lt: dict, sl_by_cat: dict | float) -> dict:
    out = {}
    for sku_id, g in df.groupby("id"):
        reg = REGIME_OF_PROFILE.get(g["demand_profile"].iloc[0], "sparse")
        q = sl_by_cat if isinstance(sl_by_cat, float) else sl_by_cat[g["cat_id"].iloc[0]]
        out[sku_id] = (k_lt[(reg, "L", q)], k_lt[(reg, "LR", q)], float(g["sigma_sku"].iloc[0]))
    return out


def choose_cost_optimal_sl(cal_df: pd.DataFrame, col: str, k_lt: dict) -> dict:
    best = {}
    for cat, cg in cal_df.groupby("cat_id"):
        costs = {}
        for q in SL_GRID:
            total = 0.0
            for _, wg in cg.groupby("window_start"):
                total += evaluate_inventory_policy(wg, col, k_by_sku=k_map_for(wg, k_lt, q))["Cost Total ($)"]
            costs[q] = total
        best[cat] = min(costs, key=costs.get)
    return best


def evaluate(df: pd.DataFrame, group_label: dict | None = None) -> tuple[list, list]:
    rows, cov = [], []
    for model_name, p_col in MODEL_MAP.items():
        f_metrics = aggregate_forecast_metrics(df, p_col)
        inv_metrics = evaluate_inventory_policy(df, point_col=p_col, quantile_col=f"{p_col}_q90")
        rows.append({**(group_label or {}), "Model": model_name, **f_metrics, **inv_metrics})
        cov.append({
            **(group_label or {}),
            "Model": model_name,
            **{f"Acoperire P{int(q * 100)} (%)": round(
                float((df["demand"] <= df[f"{p_col}_q{int(q * 100)}"]).mean() * 100), 1)
               for q in LEVELS},
        })
    return rows, cov


def main():
    raw_parquet = PROCESSED_DIR / "ecommerce_m5_subset.parquet"
    if not raw_parquet.exists():
        print("1. Rulez preprocesarea datelor M5...")
        build_ecommerce_dataset()

    print("2. Încarc datasetul și construiesc trăsăturile (Feature Engineering)...")
    df = pd.read_parquet(raw_parquet)
    df_feat = create_features(df, horizon=HORIZON)
    test_start = df_feat["date"].max() - pd.Timedelta(days=HORIZON - 1)

    print("3. ETAPA 1: Prophet structural out-of-sample pe blocuri de 28 de zile...")
    prophet_oos = prophet_out_of_sample_blocks(df, anchor=test_start, horizon=HORIZON)
    df_feat = df_feat.merge(prophet_oos, on=["id", "date"], how="left")

    n_windows = N_CAL_WINDOWS + N_EVAL_WINDOWS
    starts = [test_start - pd.Timedelta(days=HORIZON * k) for k in range(n_windows - 1, -1, -1)]
    print(f"4. ETAPA 2 + baseline-uri pe {n_windows} ferestre rolling-origin "
          f"({starts[0].date()} -> {(test_start + pd.Timedelta(days=HORIZON - 1)).date()})...")
    windows = []
    for s in starts:
        windows.append(run_window(df_feat, s))
        print(f"   [OK] fereastra {s.date()}")

    scales = compute_naive_scales(df_feat[df_feat["date"] < test_start])

    print("5. Backtest: fiecare fereastră e calibrată DOAR pe cele 3 ferestre dinaintea ei...")
    bt_rows, dec_rows, abl_rows = [], [], []
    for i in range(N_CAL_WINDOWS, n_windows):
        cal_df = pd.concat(windows[i - N_CAL_WINDOWS:i])
        target, weights, class_weights, conformal_k, decision = calibrate_and_apply(cal_df, windows[i])
        target = target.merge(scales, on="id", how="left")
        is_test = i == n_windows - 1
        label = {"Fereastră": f"{starts[i].date()}" + (" (TEST)" if is_test else "")}
        r, _ = evaluate(target, label)
        bt_rows += r

        for name, col in DECISION_MODELS.items():
            d = decision[col]
            inv = evaluate_inventory_policy(target, col, k_by_sku=k_map_for(target, d["k_lt"], d["sl_by_cat"]))
            dec_rows.append({**label, "Model": name, **aggregate_forecast_metrics(target, col), **inv,
                             "SL ales (FOODS/HOBBIES/HOUSEHOLD)": "/".join(
                                 f"{d['sl_by_cat'].get(c, float('nan')):.3g}" for c in ["FOODS", "HOBBIES", "HOUSEHOLD"])})

        ia = decision["pred_ia_hybrid"]
        ar = decision["pred_auto_arima"]
        ablation = [
            ("A0. ARIMA + cuantile zilnice P90 (clasic)", "pred_auto_arima",
             dict(quantile_col="pred_auto_arima_q90")),
            ("A1. Two-Stage Hybrid (ponderi globale) + cuantile zilnice P90", "pred_hybrid_ensemble",
             dict(quantile_col="pred_hybrid_ensemble_q90")),
            ("A2. + ponderi pe clasă de cerere și TSB (IA-Hybrid) + cuantile zilnice P90", "pred_ia_hybrid",
             dict(quantile_col="pred_ia_hybrid_q90")),
            ("A3. + conformal pe lead-time, pe clasă (P90)", "pred_ia_hybrid",
             dict(k_by_sku=k_map_for(target, ia["k_lt"], 0.90))),
            ("A4. + nivel de serviciu optim din cost (PROPUS complet)", "pred_ia_hybrid",
             dict(k_by_sku=k_map_for(target, ia["k_lt"], ia["sl_by_cat"]))),
            ("B. ARIMA + stratul de decizie propus (A3+A4)", "pred_auto_arima",
             dict(k_by_sku=k_map_for(target, ar["k_lt"], ar["sl_by_cat"]))),
        ]
        for name, col, kw in ablation:
            inv = evaluate_inventory_policy(target, col, **kw)
            abl_rows.append({**label, "Configurație": name, "MAE": aggregate_forecast_metrics(target, col)["MAE"], **inv})

        if is_test:
            test_df, test_weights, test_class_w, test_k, test_decision = (
                target, weights, class_weights, conformal_k, decision)
        print(f"   {label['Fereastră']}: SL optim IA-Hybrid {ia['sl_by_cat']}; "
              f"ponderi sparse {({k: v for k, v in class_weights['sparse'].items() if v > 0})}")

    def mean_over_windows(df, key):
        cols = [c for c in df.columns if c not in ("Fereastră", key) and pd.api.types.is_numeric_dtype(df[c])]
        return df.groupby(key, sort=False)[cols].mean().round(4).reset_index()

    backtest_df = pd.DataFrame(bt_rows)
    backtest_summary = mean_over_windows(backtest_df, "Model")
    decision_df = pd.DataFrame(dec_rows)
    decision_summary = mean_over_windows(decision_df, "Model")
    ablation_df = pd.DataFrame(abl_rows)
    ablation_summary = mean_over_windows(ablation_df, "Configurație")

    for q in LEVELS:
        test_df[f"pred_q{int(q * 100)}"] = test_df[f"pred_ia_hybrid_q{int(q * 100)}"]

    summary_rows, cov_rows = evaluate(test_df)
    summary_df = pd.DataFrame(summary_rows)
    coverage_df = pd.DataFrame(cov_rows)
    pd.set_option("display.width", 250)
    print("\n=== TEST OFICIAL (ultimele 28 de zile), politică clasică P90 ===")
    print(summary_df.to_string(index=False))
    print("\n=== BACKTEST: MEDIA PE 4 FERESTRE x 28 ZILE ===")
    print(backtest_summary.to_string(index=False))
    print("\n=== STRAT DE DECIZIE PROPUS (media pe 4 ferestre) ===")
    print(decision_summary.to_string(index=False))
    print("\n=== ABLAȚIE (media pe 4 ferestre) ===")
    print(ablation_summary.to_string(index=False))
    print("\n=== ABLAȚIE (doar TEST) ===")
    print(ablation_df[ablation_df["Fereastră"].str.contains("TEST")].to_string(index=False))

    cat_rows = []
    for cat_id, cat_group in test_df.groupby("cat_id"):
        r, _ = evaluate(cat_group, {"Categorie": cat_id})
        cat_rows += r
    cat_summary_df = pd.DataFrame(cat_rows)

    train_df = df_feat[df_feat["date"] < test_start]
    train_df.sort_values(["id", "date"]).groupby("id").tail(60).to_parquet(
        PROCESSED_DIR / "history_context.parquet", index=False
    )
    test_df.to_parquet(PROCESSED_DIR / "test_predictions.parquet", index=False)
    summary_df.to_csv(PROCESSED_DIR / "model_comparison_global.csv", index=False)
    cat_summary_df.to_csv(PROCESSED_DIR / "model_comparison_by_category.csv", index=False)
    coverage_df.to_csv(PROCESSED_DIR / "quantile_calibration.csv", index=False)
    backtest_df.to_csv(PROCESSED_DIR / "backtest_by_window.csv", index=False)
    backtest_summary.to_csv(PROCESSED_DIR / "backtest_summary.csv", index=False)
    decision_df.to_csv(PROCESSED_DIR / "decision_layer_by_window.csv", index=False)
    decision_summary.to_csv(PROCESSED_DIR / "decision_layer_summary.csv", index=False)
    ablation_df.to_csv(PROCESSED_DIR / "ablation_by_window.csv", index=False)
    ablation_summary.to_csv(PROCESSED_DIR / "ablation_summary.csv", index=False)

    def k_to_json(k_lt):
        return {f"{reg}|{kind}|{q}": v for (reg, kind, q), v in k_lt.items()}

    with open(PROCESSED_DIR / "ensemble_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "ensemble_weights": test_weights,
                "class_weights": test_class_w,
                "conformal_multipliers": {c: {str(q): k for q, k in v.items()} for c, v in test_k.items()},
                "decision_layer": {
                    col: {"k_lt": k_to_json(d["k_lt"]), "sl_by_cat": d["sl_by_cat"]}
                    for col, d in test_decision.items()
                },
                "sl_grid": list(SL_GRID),
                "calibration_windows": [str(s.date()) for s in starts[-1 - N_CAL_WINDOWS:-1]],
                "feature_cols": FEATURE_COLS,
            },
            f, indent=2, ensure_ascii=False,
        )
    print(f"\nToate rezultatele au fost salvate în {PROCESSED_DIR}!")


if __name__ == "__main__":
    main()
