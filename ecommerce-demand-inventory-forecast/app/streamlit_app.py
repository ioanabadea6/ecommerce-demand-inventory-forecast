import json
import sys
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from inventory import simulate_sku_inventory, compute_forecast_metrics

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

COLORS = {
    "actual": "#38BDF8",
    "history": "#94A3B8",
    "hybrid": "#F97316",
    "hybrid_fill": "rgba(249, 115, 22, 0.22)",
    "hybrid_line": "rgba(249, 115, 22, 0.70)",
    "arima": "#2DD4BF",
    "promo": "#FB7185",
    "stock": "#10B981",
    "stock_base": "#94A3B8",
    "rop": "#F43F5E",
    "safety": "#A78BFA",
    "order": "#FBBF24",
    "demand_bar": "rgba(56, 189, 248, 0.35)",
}

st.set_page_config(
    page_title="E-Commerce Demand & Inventory AI",
    page_icon="",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
        div[data-testid="stMetricValue"] { font-size: 1.65rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Prognoza Cererii & Optimizarea Stocurilor E-Commerce")
st.caption(
    "IA-Hybrid (Inventory-Aware Two-Stage Hybrid): Etapa 1 Prophet structural (out-of-sample) → Etapa 2 "
    "Regime-LightGBM + HistGBM + TSB, combinate cu ponderi pe clasă de cerere; strat de decizie cu conformal "
    "calibrat direct pe cererea din lead-time și nivel de serviciu optim din cost (stocare vs. ruptură). "
    "Promoțiile și lead-time-ul sunt variabile SIMULATE (marcate cu prefixul sim_)."
)


@st.cache_data
def load_data():
    hist = pd.read_parquet(PROCESSED_DIR / "history_context.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    global_comp = pd.read_csv(PROCESSED_DIR / "model_comparison_global.csv")
    cat_comp = pd.read_csv(PROCESSED_DIR / "model_comparison_by_category.csv")
    calib = pd.read_csv(PROCESSED_DIR / "quantile_calibration.csv")
    bt_sum = pd.read_csv(PROCESSED_DIR / "backtest_summary.csv")
    bt_win = pd.read_csv(PROCESSED_DIR / "backtest_by_window.csv")
    dec_sum = pd.read_csv(PROCESSED_DIR / "decision_layer_summary.csv")
    abl_sum = pd.read_csv(PROCESSED_DIR / "ablation_summary.csv")
    abl_win = pd.read_csv(PROCESSED_DIR / "ablation_by_window.csv")
    with open(PROCESSED_DIR / "ensemble_config.json", encoding="utf-8") as f:
        config = json.load(f)
    return hist, test, global_comp, cat_comp, calib, config, bt_sum, bt_win, dec_sum, abl_sum, abl_win


(hist_df, test_df, global_comp, cat_comp, calib_df, ens_config, bt_summary, bt_window,
 dec_summary, abl_summary, abl_window) = load_data()

PROPOSED = "pred_ia_hybrid"
BASELINE = "pred_auto_arima"
REGIME_OF_PROFILE = {"Smooth": "regular", "Erratic": "regular", "Intermittent": "sparse", "Lumpy": "sparse"}


def q_col(model_col: str, q: float) -> str:
    return f"{model_col}_q{round(q * 1000) / 10:g}".replace(".", "_")


def decision_k(model_col: str, regime: str, q: float) -> tuple[float, float]:
    k = ens_config["decision_layer"][model_col]["k_lt"]
    return k[f"{regime}|L|{q}"], k[f"{regime}|LR|{q}"]

st.sidebar.header("Parametri Produs & Stoc")
selected_cat = st.sidebar.selectbox(
    "1. Categorie Produs", sorted(test_df["cat_id"].unique())
)
skus_in_cat = sorted(test_df[test_df["cat_id"] == selected_cat]["id"].unique())
selected_sku = st.sidebar.selectbox("2. Produs (SKU)", skus_in_cat)

sku_test = test_df[test_df["id"] == selected_sku].sort_values("date").copy()
sku_hist = hist_df[hist_df["id"] == selected_sku].sort_values("date").tail(28).copy()

profile = sku_test["demand_profile"].iloc[0]
adi_val = sku_test["adi"].iloc[0]
cv2_val = sku_test["cv2"].iloc[0]

regime = REGIME_OF_PROFILE.get(profile, "sparse")
opt_sl = float(ens_config["decision_layer"][PROPOSED]["sl_by_cat"][selected_cat])
opt_sl_base = float(ens_config["decision_layer"][BASELINE]["sl_by_cat"][selected_cat])
OPT_LABEL = f"Optim din cost (auto: P{opt_sl * 100:g})"
service_level = st.sidebar.radio(
    "3. Nivel de Serviciu Țintă",
    options=[OPT_LABEL, "80% (P80)", "90% (P90)", "95% (P95)"],
    index=0,
    help="„Optim din cost” = nivelul care minimizează costul de stocare + ruptură, ales pe ferestrele "
         "de calibrare (newsvendor empiric), separat pe categorie.",
)
if service_level == OPT_LABEL:
    sl_prop, sl_base = opt_sl, opt_sl_base
else:
    sl_prop = sl_base = {"80% (P80)": 0.80, "90% (P90)": 0.90, "95% (P95)": 0.95}[service_level]
quantile_col = q_col(PROPOSED, sl_prop)
sigma_sku = float(sku_test["sigma_sku"].iloc[0])
kL, kLR = decision_k(PROPOSED, regime, sl_prop)
kL_b, kLR_b = decision_k(BASELINE, regime, sl_base)

default_lt = int(sku_test["sim_lead_time_days"].iloc[0])
custom_lt = st.sidebar.slider(
    "4. Lead-Time Aprovizionare (zile)",
    min_value=1,
    max_value=10,
    value=default_lt,
    help=f"Valoare implicită pentru categoria {selected_cat}: {default_lt} zile.",
)

sim_df = simulate_sku_inventory(
    sku_test,
    point_col=PROPOSED,
    quantile_col=quantile_col,
    lead_time_days=custom_lt,
    k_L=kL, k_LR=kLR, sigma=sigma_sku,
)

sim_base_df = simulate_sku_inventory(
    sku_test,
    point_col=BASELINE,
    quantile_col=q_col(BASELINE, sl_base),
    lead_time_days=custom_lt,
    k_L=kL_b, k_LR=kLR_b, sigma=sigma_sku,
)

mae_scale = float(sku_test["mae_scale"].iloc[0])
mse_scale = float(sku_test["mse_scale"].iloc[0])
sku_metrics = compute_forecast_metrics(
    sku_test["demand"].values, sku_test[PROPOSED].values, mae_scale, mse_scale
)
base_metrics = compute_forecast_metrics(
    sku_test["demand"].values, sku_test["pred_auto_arima"].values, mae_scale, mse_scale
)

fill_rate = (1.0 - sim_df["stockout_units"].sum() / max(sim_df["demand"].sum(), 1.0)) * 100.0
base_fill_rate = (
    1.0 - sim_base_df["stockout_units"].sum() / max(sim_base_df["demand"].sum(), 1.0)
) * 100.0

so_days = int(sim_df["is_stockout_day"].sum())
base_so_days = int(sim_base_df["is_stockout_day"].sum())

mae_delta = sku_metrics["MAE"] - base_metrics["MAE"]
fill_delta = fill_rate - base_fill_rate
so_delta = so_days - base_so_days
cost_total = float(sim_df["holding_cost"].sum() + sim_df["stockout_cost"].sum())
base_cost_total = float(sim_base_df["holding_cost"].sum() + sim_base_df["stockout_cost"].sum())

c1, c2, c3, c4, c5, c6 = st.columns(6)

with c1:
    with st.container(border=True):
        st.metric(
            "Profil Cerere",
            f"{profile}",
            f"ADI {adi_val} | CV² {cv2_val}",
            delta_color="off",
        )
with c2:
    with st.container(border=True):
        st.metric(
            "MAE (IA-Hybrid)",
            f"{sku_metrics['MAE']:.2f} buc.",
            f"{mae_delta:+.2f} vs. ARIMA",
            delta_color="inverse",
        )
with c3:
    with st.container(border=True):
        st.metric(
            "MASE",
            f"{sku_metrics.get('MASE', float('nan')):.2f}",
            f"RMSSE {sku_metrics.get('RMSSE', float('nan')):.2f} | sMAPE {sku_metrics['sMAPE (%)']:.0f}%",
            delta_color="off",
        )
with c4:
    with st.container(border=True):
        st.metric(
            "Fill Rate (Onorare)",
            f"{fill_rate:.1f}%",
            f"{fill_delta:+.1f}% vs. ARIMA",
            delta_color="normal",
        )
with c5:
    with st.container(border=True):
        st.metric(
            "Zile Ruptură Stoc",
            f"{so_days} / {len(sim_df)} zile",
            f"{so_delta:+d} zile vs. ARIMA",
            delta_color="inverse",
        )
with c6:
    with st.container(border=True):
        st.metric(
            "Cost Total (simulat)",
            f"${cost_total:.2f}",
            f"{cost_total - base_cost_total:+.2f} $ vs. ARIMA",
            delta_color="inverse",
        )

last_row = sim_df.iloc[-1]
total_orders = int((sim_df["order_placed"] > 0).sum())
total_units_ordered = float(sim_df["order_placed"].sum())

if so_days == 0:
    st.success(
        f"**Status Operațional Optim ({selected_sku}):** 0 rupturi de stoc în orizontul de 28 de zile "
        f"(Fill Rate **{fill_rate:.1f}%**). Au fost plasate **{total_orders} comenzi** "
        f"(total **{total_units_ordered:.0f} buc.**), iar ROP curent recomandat este **{last_row['reorder_point']:.1f} buc.** "
        f"(Safety Stock: **{last_row['safety_stock']:.1f} buc.**)."
    )
elif fill_rate >= 90.0:
    st.warning(
        f"**Atenție Moderată ({selected_sku}):** {so_days} zile cu ruptură parțială de stoc "
        f"(Fill Rate **{fill_rate:.1f}%**). Poți crește nivelul de serviciu la **P95** din panoul stâng "
        f"pentru protecție suplimentară. ROP curent: **{last_row['reorder_point']:.1f} buc.**"
    )
else:
    st.error(
        f"**Risc Ridicat de Stock-out ({selected_sku}):** {so_days} zile cu ruptură de stoc "
        f"(Fill Rate **{fill_rate:.1f}%**). Recomandare: creșterea cuantilei la **P95** sau reducerea "
        f"lead-time-ului de la furnizor (actual: {custom_lt} zile)."
    )

tab1, tab2, tab3 = st.tabs([
    " Prognoză Cerere (Forecast vs. Actual)",
    " Simulare Stoc & Reorder Point",
    " Analiză Comparativă Modele & Categorii",
])

with tab1:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=sku_hist["date"], y=sku_hist["demand"],
        mode="lines", name="Istoric Vânzări (Train)",
        line=dict(color=COLORS["history"], dash="dot", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=sku_test["date"], y=sku_test["demand"],
        mode="lines+markers", name="Cerere Reală (Actual)",
        line=dict(color=COLORS["actual"], width=2.5),
        marker=dict(size=6),
    ))
    fig.add_trace(go.Scatter(
        x=sku_test["date"], y=sku_test[PROPOSED],
        mode="lines+markers", name="IA-Hybrid (Propus)",
        line=dict(color=COLORS["hybrid"], width=2.5),
        marker=dict(size=6),
    ))
    fig.add_trace(go.Scatter(
        x=sku_test["date"], y=sku_test[quantile_col],
        mode="lines", name=f"Limită Superioară zilnică (P{sl_prop * 100:g})",
        line=dict(color=COLORS["hybrid_line"], width=1.2),
        fill="tonexty", fillcolor=COLORS["hybrid_fill"],
    ))
    fig.add_trace(go.Scatter(
        x=sku_test["date"], y=sku_test["pred_auto_arima"],
        mode="lines", name="Baseline ARIMA",
        line=dict(color=COLORS["arima"], dash="dash", width=2),
    ))

    promo_days = sku_test[sku_test["sim_promo_active"] == 1]
    if not promo_days.empty:
        fig.add_trace(go.Scatter(
            x=promo_days["date"], y=promo_days["demand"],
            mode="markers", name="Zi cu Promoție (simulat)",
            marker=dict(color=COLORS["promo"], size=11, symbol="star"),
        ))

    split_date_str = str(sku_test["date"].iloc[0].date())
    fig.add_shape(
        type="line",
        x0=split_date_str, x1=split_date_str,
        y0=0, y1=1, yref="paper",
        line=dict(color="#94A3B8", width=1.5, dash="dash"),
    )
    fig.add_annotation(
        x=split_date_str, y=0.97, yref="paper",
        xanchor="left", yanchor="top", xshift=6,
        text="Start Prognoză (28 zile)",
        showarrow=False,
        font=dict(size=12, color="#64748B"),
    )

    fig.update_traces(selector=dict(name="Cerere Reală (Actual)"), line=dict(width=3), marker=dict(size=7))
    fig.update_traces(selector=dict(name="IA-Hybrid (Propus)"), line=dict(width=3), marker=dict(size=7))
    fig.update_traces(selector=dict(name="Baseline ARIMA"), line=dict(width=2.2))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(text=f"Evoluția Cererii și Prognoza pe 28 de Zile — {selected_sku}", x=0, font=dict(size=17)),
        xaxis=dict(title="Dată", showgrid=True, gridcolor="rgba(148, 163, 184, 0.15)"),
        yaxis=dict(title="Unități vândute", showgrid=True, gridcolor="rgba(148, 163, 184, 0.20)",
                   rangemode="tozero"),
        hovermode="x unified",
        height=540,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=12),
        ),
        margin=dict(t=60, b=120, l=45, r=20),
    )
    st.plotly_chart(fig, width="stretch")

with tab2:
    show_baseline_stock = st.checkbox(
        "Suprapune evoluția stocului Baseline (ARIMA) pentru comparație",
        value=False,
    )

    fig_inv = go.Figure()
    fig_inv.add_trace(go.Bar(
        x=sim_df["date"], y=sim_df["demand"],
        name="Cerere Zilnică Reală", marker_color=COLORS["demand_bar"],
    ))
    fig_inv.add_trace(go.Scatter(
        x=sim_df["date"], y=sim_df["ending_stock"],
        mode="lines+markers", name="Stoc Disponibil (IA-Hybrid)",
        line=dict(color=COLORS["stock"], width=3),
    ))

    if show_baseline_stock:
        fig_inv.add_trace(go.Scatter(
            x=sim_base_df["date"], y=sim_base_df["ending_stock"],
            mode="lines", name="Stoc Disponibil (Baseline ARIMA)",
            line=dict(color=COLORS["stock_base"], width=2, dash="dashdot"),
        ))

    fig_inv.add_trace(go.Scatter(
        x=sim_df["date"], y=sim_df["reorder_point"],
        mode="lines", name="Reorder Point (ROP)",
        line=dict(color=COLORS["rop"], dash="dash", width=2),
    ))
    fig_inv.add_trace(go.Scatter(
        x=sim_df["date"], y=sim_df["safety_stock"],
        mode="lines", name="Safety Stock (Stoc Siguranță)",
        line=dict(color=COLORS["safety"], dash="dot", width=2),
    ))

    orders_df = sim_df[sim_df["order_placed"] > 0]
    if not orders_df.empty:
        fig_inv.add_trace(go.Scatter(
            x=orders_df["date"], y=orders_df["ending_stock"],
            mode="markers", name="Comandă Plasată",
            marker=dict(color=COLORS["order"], size=13, symbol="triangle-up", line=dict(color="#FFFFFF", width=1)),
        ))

    fig_inv.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(
            text=f"Simulare Dinamică Stoc (Lead-Time = {custom_lt} zile, Nivel Serviciu = P{sl_prop * 100:g})",
            x=0,
        ),
        xaxis_title="Dată",
        yaxis_title="Unități",
        hovermode="x unified",
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        margin=dict(t=85, b=40, l=40, r=20),
    )
    st.plotly_chart(fig_inv, width="stretch")

    col_t_left, col_t_right = st.columns([3, 1])
    with col_t_left:
        st.subheader("Jurnal Zilnic de Recomandări Aprovizionare")
    with col_t_right:
        csv_export = sim_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Descarcă Plan (CSV)",
            data=csv_export,
            file_name=f"plan_aprovizionare_{selected_sku}_LT{custom_lt}.csv",
            mime="text/csv",
            width="stretch",
        )

    display_cols = [
        "date", "demand", "forecast", "safety_stock", "reorder_point",
        "order_placed", "order_arrived", "ending_stock", "stockout_units",
    ]
    journal_df = sim_df[display_cols].copy()
    journal_df["date"] = pd.to_datetime(journal_df["date"]).dt.strftime("%Y-%m-%d")

    def highlight_inventory_events(row):
        if row["stockout_units"] > 0:
            return ["background-color: #FEE2E2; color: #991B1B"] * len(row)
        if row["order_placed"] > 0:
            return ["background-color: #DCFCE7; color: #166534"] * len(row)
        return [""] * len(row)

    styled_journal = (
        journal_df.style
        .apply(highlight_inventory_events, axis=1)
        .format({
            "demand": "{:.0f}",
            "forecast": "{:.2f}",
            "safety_stock": "{:.2f}",
            "reorder_point": "{:.2f}",
            "order_placed": "{:.1f}",
            "order_arrived": "{:.1f}",
            "ending_stock": "{:.1f}",
            "stockout_units": "{:.1f}",
        })
    )
    journal_col_config = {
        "date": st.column_config.TextColumn("Dată", help="Ziua din simulare"),
        "demand": st.column_config.NumberColumn("Vânzări Reale", help="Unități cerute efectiv de clienți"),
        "forecast": st.column_config.NumberColumn("Prognoză Cerere", help="Cererea estimată de modelul IA-Hybrid"),
        "safety_stock": st.column_config.NumberColumn("Stoc Siguranță", help="Rezervă calculată din cuantila aleasă"),
        "reorder_point": st.column_config.NumberColumn("Prag Comandă (ROP)",
                                                       help="Nivelul la care se plasează comanda"),
        "order_placed": st.column_config.NumberColumn("Comandă Plasată", help="Unități comandate azi către furnizor"),
        "order_arrived": st.column_config.NumberColumn("Marfă Sosită", help="Unități recepționate azi în depozit"),
        "ending_stock": st.column_config.NumberColumn("Stoc Final Zi", help="Stoc disponibil la închiderea zilei"),
        "stockout_units": st.column_config.NumberColumn("Lipsă Stoc (buc.)", help="Unități cerute dar neonorate"),
    }

    st.dataframe(
        styled_journal,
        width="stretch",
        hide_index=True,
        column_config=journal_col_config,
    )

with tab3:
    st.subheader("Comparație Globală — Test Oficial (60 SKU, 28 zile, politică clasică P90)")
    st.caption(
        "Toate modelele sunt evaluate cu aceeași politică de stoc, la nivel de serviciu P90, "
        "cu cuantile calibrate conformal pe 3 ferestre de validare (rolling-origin). "
        "MASE / RMSSE < 1 înseamnă mai bine decât prognoza naive 1-pas din train; "
        "sMAPE este afișat, dar e instabil la cerere intermitentă (multe zile cu 0)."
    )

    col_cfg = {
        "Model": st.column_config.TextColumn("Model Evaluat", width="large"),
        "MAE": st.column_config.NumberColumn("MAE", format="%.4f"),
        "RMSE": st.column_config.NumberColumn("RMSE", format="%.4f"),
        "sMAPE (%)": st.column_config.NumberColumn("sMAPE (%)", format="%.2f%%"),
        "MASE": st.column_config.NumberColumn("MASE", format="%.4f"),
        "RMSSE": st.column_config.NumberColumn("RMSSE", format="%.4f"),
        "Stoc Mediu (buc./SKU/zi)": st.column_config.NumberColumn("Stoc Mediu (buc./SKU/zi)", format="%.2f"),
        "Cost Total ($)": st.column_config.NumberColumn("Cost Total ($)", format="%.2f"),
        "Configurație": st.column_config.TextColumn("Configurație", width="large"),
        "Fill Rate (%)": st.column_config.ProgressColumn(
            "Fill Rate (%)", min_value=0, max_value=100, format="%.2f%%"
        ),
        "Stock-out Days (%)": st.column_config.NumberColumn(
            "Stock-out Days (%)", format="%.2f%%"
        ),
    }
    st.dataframe(
        global_comp,
        width="stretch",
        hide_index=True,
        column_config=col_cfg,
    )

    st.subheader("Contribuția propusă: Strat de Decizie Orientat pe Stoc (media pe 4 ferestre)")
    st.caption(
        "Același strat de decizie (conformal pe lead-time pe clasă + nivel de serviciu optim din cost) aplicat "
        "peste mai mulți predictori. Costurile sunt SIMULATE: stocare 50%/an (FOODS) sau 25%/an din preț, "
        "ruptură 35% din preț pe unitate pierdută."
    )
    st.dataframe(dec_summary, width="stretch", hide_index=True, column_config=col_cfg)
    st.markdown("**Studiu de ablație** (fiecare rând adaugă o componentă; media pe 4 ferestre)")
    st.dataframe(abl_summary, width="stretch", hide_index=True, column_config=col_cfg)
    with st.expander("Ablație pe fiecare fereastră"):
        st.dataframe(abl_window, width="stretch", hide_index=True)

    st.subheader("Backtest Rolling-Origin (4 ferestre × 28 zile, ultima = testul oficial)")
    st.caption(
        "Fiecare fereastră este prognozată cu modele antrenate doar pe trecut, iar ponderile ansamblului "
        "și calibrarea cuantilelor sunt alese pe cele 3 ferestre dinaintea ei. "
        "Media pe 4 ferestre e mai robustă decât o singură fereastră de 28 de zile."
    )
    st.dataframe(bt_summary, width="stretch", hide_index=True, column_config=col_cfg)
    mae_win = bt_window.pivot(index="Model", columns="Fereastră", values="MAE").reset_index()
    st.markdown("**MAE pe fiecare fereastră**")
    st.dataframe(mae_win, width="stretch", hide_index=True)

    col_cal, col_w = st.columns([3, 2])
    with col_cal:
        st.markdown("**Calibrarea cuantilelor pe test** (procent zile cu cererea ≤ limita; ideal ≈ nivelul nominal)")
        st.dataframe(calib_df, width="stretch", hide_index=True)
    with col_w:
        st.markdown("**Ponderile IA-Hybrid pe clasă de cerere** (alese pe cele 3 ferestre anterioare testului)")
        w_df = pd.DataFrame(
            [{"Clasă": reg, "Membru": k.replace("pred_", ""), "Pondere": v}
             for reg, ws in ens_config["class_weights"].items() for k, v in ws.items() if v > 0]
        )
        st.dataframe(w_df, width="stretch", hide_index=True)

    st.divider()
    col_left, col_right = st.columns(2)
    cat_palette = ["#94A3B8", "#64748B", "#2DD4BF", "#A3E635", "#0EA5E9", "#10B981", "#8B5CF6", "#FBBF24", "#F97316"]

    with col_left:
        fig_mae = px.bar(
            cat_comp,
            x="Categorie",
            y="MAE",
            color="Model",
            barmode="group",
            color_discrete_sequence=cat_palette,
            title="Eroarea Medie Absolută (MAE) pe Categorii",
        )
        fig_mae.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title=None,
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.18,
                xanchor="center",
                x=0.5,
                title=None,
            ),
            margin=dict(t=55, b=110, l=40, r=20),
            height=470,
        )
        st.plotly_chart(fig_mae, width="stretch")

    with col_right:
        fig_so = px.bar(
            cat_comp,
            x="Categorie",
            y="Fill Rate (%)",
            color="Model",
            barmode="group",
            color_discrete_sequence=cat_palette,
            title="Rata de Onorare a Cererii (Fill Rate %) pe Categorii",
        )
        fig_so.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title=None,
            yaxis=dict(range=[0, 105]),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.18,
                xanchor="center",
                x=0.5,
                title=None,
            ),
            margin=dict(t=55, b=110, l=40, r=20),
            height=470,
        )
        st.plotly_chart(fig_so, width="stretch")