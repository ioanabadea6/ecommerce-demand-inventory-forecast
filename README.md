# 📦 Prognoza Cererii și Recomandarea Dinamică a Nivelului de Stoc pentru o Platformă E-Commerce (P08)

Sistem *end-to-end* de prognoză probabilistică a cererii la nivel de produs (SKU) și optimizare dinamică a aprovizionării, dezvoltat în Python pe setul de date **M5 Forecasting – Accuracy**.

Arhitectura propusă — **Two-Stage Structural-Transient Hybrid Ensemble & Probabilistic Inventory Engine** — separă semnalul structural (trend, sezonalitate, sărbători) de fluctuațiile non-liniare (preț, promoții, lag-uri), rutează automat produsele în funcție de regimul cererii (clasificarea **Syntetos–Boylan**: $\text{ADI} / CV^2$) și transformă cuantilele prognozate ($P_{80}, P_{90}, P_{95}$) în decizii operaționale zilnice (**Safety Stock**, **Reorder Point** și comenzi cu *lead-time*).

---

## 🎯 Funcționalități Principale

- **Construirea seriilor temporale & segmentare ADI / CV²:** Preprocesare automată M5 pe 60 de SKU-uri din 3 categorii (`FOODS`, `HOBBIES`, `HOUSEHOLD`) pe ultimii 2 ani (730 de zile) și clasificare în 4 regimuri: *Smooth*, *Erratic*, *Intermittent* și *Lumpy*.
- **Inginerie de trăsături fără *data leakage*:** Lag-uri decalate cu orizontul de prognoză ($H = 28$ zile: lag 28, 35, 42, 56), statistici pe ferestre glisante (7, 14, 28 zile) și dinamica prețului.
- **Factori exogeni reali & simulați:** Preț săptămânal (`sell_price`), variații de preț, sărbători/evenimente (`event_name_1`), calendar, plus variabile sintetice de e-commerce marcate explicit cu prefixul `sim_` (`sim_promo_active`, `sim_promo_discount`, `sim_lead_time_days`).
- **Benchmarking complet (6 modele):**
  - *Baselines statistice:* **Naive**, **Seasonal Naive** (7 zile) și **Auto-ARIMA** per SKU (selecție AIC).
  - *Arhitectura hibridă propusă:* **Prophet Structural** (Etapa 1) + **Regime-Aware LightGBM** (*Poisson* pentru serii regulate, *Tweedie* pentru serii intermitente) + **HistGradientBoosting** + **Quantile Regression** ($P_{50}, P_{80}, P_{90}, P_{95}$).
- **Motor dinamic de simulare a stocului:** Calculează zilnic *Safety Stock*, *Reorder Point (ROP)*, comenzile în tranzit (*pipeline orders*), *Fill Rate (%)*, *Stock-out Days (%)* și *Overstock Proxy*.
- **Dashboard interactiv Streamlit (Light & Dark Mode):** Grafice *Forecast vs. Actual*, simulator *What-If* pentru *lead-time* și nivelul de serviciu ($P_{80}/P_{90}/P_{95}$), jurnal zilnic de aprovizionare cu export CSV și analiză comparativă globală și pe categorii.

---

## 📁 Structura Repository-ului

```text
ecommerce-demand-inventory-forecast/
├── app/
│   └── streamlit_app.py            # Dashboard interactiv (Demo funcțional)
├── data/
│   ├── raw/                        # Fișierele brute M5 (descărcate local de pe Kaggle; ignorate în Git)
│   └── processed/                  # Artefacte generate automat (.parquet, .csv)
├── src/
│   ├── preprocessing.py            # Eșantionare M5, clasificare ADI/CV², variabile exogene
│   ├── features.py                 # Lag-uri multi-orizont, ferestre glisante, preț efectiv
│   ├── models.py                   # Naive, Seasonal Naive, Auto-ARIMA & Two-Stage Hybrid Ensemble
│   ├── inventory.py                # Calcul metrici + simulator zilnic de stoc (ROP, Safety Stock)
│   └── run_pipeline.py             # Script master pentru rularea întregului experiment
├── .gitignore                      # Exclude .venv/, .idea/ și datele brute M5
├── requirements.txt                # Dependențe Python
└── README.md
```

---

## ⚙️ Cerințe și Instalare

### 1. Clonarea repository-ului
```bash
git clone git@github.com:ioanabadea6/ecommerce-demand-inventory-forecast.git
cd ecommerce-demand-inventory-forecast
```

### 2. Crearea și activarea mediului virtual (Python 3.10+)

**Windows (PowerShell):**
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(Dacă `python` este în PATH, poți folosi `python -m venv .venv`.)*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalarea dependențelor
```bash
pip install -r requirements.txt
```

---

## 📊 Pregătirea Setului de Date (M5 Forecasting)

Fișierele brute M5 nu sunt incluse în repository din cauza dimensiunii lor.

1. Descarcă arhiva oficială **M5 Forecasting - Accuracy** de pe Kaggle:  
   [https://www.kaggle.com/competitions/m5-forecasting-accuracy/data](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
2. Dezarhivează și copiază următoarele fișiere în folderul `data/raw/`:
   - `sales_train_evaluation.csv` *(sau `sales_train_validation.csv`)*
   - `calendar.csv`
   - `sell_prices.csv`

---

## 🚀 Reproducerea Experimentelor și Rularea Aplicației

### Pasul 1: Rularea pipeline-ului experimental complet
```bash
python src/run_pipeline.py
```
Scriptul execută automat:
1. Preprocesarea setului M5 și clasificarea ADI / $CV^2$ (`data/processed/ecommerce_m5_subset.parquet`, `sku_metadata.csv`).
2. Ingineria trăsăturilor și împărțirea temporală strictă (ultimele 28 de zile = set de testare).
3. Antrenarea și evaluarea celor 6 modele (*Naive*, *Seasonal Naive*, *Auto-ARIMA*, *Prophet*, *Regime-LightGBM*, *Two-Stage Hybrid Ensemble*).
4. Simularea politicii de stoc și salvarea rezultatelor în `data/processed/` (`model_comparison_global.csv`, `model_comparison_by_category.csv`, `test_predictions.parquet`, `history_context.parquet`).

*(Timp estimat de rulare: ~1–2 minute, datorită selecției Auto-ARIMA per SKU.)*

### Pasul 2: Pornirea dashboard-ului interactiv Streamlit
```bash
streamlit run app/streamlit_app.py
```
Aplicația se va deschide local la **`http://localhost:8501`** (suportă comutare nativă Light / Dark Mode din meniul `⋮ -> Settings`).

---

## 📈 Rezultate Experimentale (60 SKU-uri, Orizont 28 Zile)

| Model Evaluat | MAE | RMSE | sMAPE (%) | Fill Rate (%) | Stock-out Days (%) | Overstock Proxy (buc./SKU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Naive (Baseline) | 1.7589 | 3.6025 | 97.14 | 77.32 | 18.87 | 13.83 |
| 2. Seasonal Naive (Baseline) | 1.4744 | 2.9133 | 91.40 | 91.09 | 5.18 | 6.86 |
| 3. Auto-ARIMA per SKU (Baseline) | **1.2874** | **2.4803** | 130.18 | 92.76 | 4.82 | 6.99 |
| 4. Prophet Structural (Etapa 1) | 1.4352 | 2.8577 | 129.46 | 84.14 | 10.77 | 8.88 |
| 5. Regime-LightGBM (Poisson/Tweedie) | 1.4145 | 2.7921 | 140.10 | **92.37** | **3.99** | 18.49 |
| **6. Two-Stage Hybrid Ensemble (Propus)** | **1.4238** | **2.8212** | **139.52** | **92.37** | **3.99** | **18.53** |

**Concluzie operațională:** Arhitectura propusă cu dimensionare cuantilică ($P_{90}$) reduce zilele de ruptură de stoc (*Stock-out Days*) la **3.99%** (față de **18.87%** la *Naive*, **5.18%** la *Seasonal Naive* și **4.82%** la *Auto-ARIMA*), oferind control interactiv în dashboard asupra compromisului *Fill Rate* vs. *Overstock*.

---

## 🛠️ Stack Tehnologic

- **Limbaj:** Python 3.10+
- **Procesare date:** `pandas`, `numpy`, `pyarrow`
- **Modele statistice & ML:** `statsmodels`, `prophet`, `lightgbm`, `scikit-learn`
- **Vizualizare & Demo:** `streamlit`, `plotly`

---

## 📚 Referințe Principale (State of the Art)

- **Long, X. et al. (2025).** *Scalable probabilistic forecasting in retail with gradient boosted trees.* International Journal of Production Economics, 279, 109449.
- **Gerum, P. C. L., Rubio-Herrero, J., Chung, M., & Giaretti, M. (2026).** *Improving high-frequency demand forecasts for omnichannel grocery retail.* International Journal of Forecasting.
- **Mayaluri, Z. L., & Mishra, S. (2026).** *Compositional zero-shot demand forecasting in retail via disentangled demand drivers.* International Journal of Forecasting.
- **Rajendran, M., & Hong, B. (2024).** *Autoregressive multimodal transformer for fashion product sales forecasting.* Applied Intelligence.
- **Syntetos, A. A., & Boylan, J. E. (2005).** *The accuracy of intermittent demand estimates.* International Journal of Forecasting, 21(2), 303–314.
