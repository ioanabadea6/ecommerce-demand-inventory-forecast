# P08 – Prognoza cererii și recomandarea nivelului de stoc (IA-Hybrid)

Sistem care prognozează cererea zilnică pe produs (date M5 Forecasting, Walmart) și transformă prognoza în recomandări de
aprovizionare: stoc de siguranță, punct de recomandă (ROP) și cantitate comandată. Rezultatele sunt prezentate într-un
dashboard Streamlit.

Modelul propus, **IA-Hybrid (Inventory-Aware Two-Stage Hybrid)**, are patru componente:
1. **Etapa 1 (structurală):** Prophet, antrenat strict out-of-sample.
2. **Etapa 2 (tranzitorie):** LightGBM pe regimuri de cerere și HistGBM.
3. **Combinare pe clase de cerere** (ADI/CV²).
4. **Strat de decizie:** stoc de siguranță calibrat conformal direct pe cererea din lead-time și nivel de serviciu ales după cost.

Detalii metodologice: raportul tehnic (`Raport_tehnic_P08_IA-Hybrid.pdf`).

---

## 1. Cerințe

| Componentă | Versiune |
|---|---|
| Python | **3.13** (testat). Minim 3.11, cerut de pandas 3.x |
| Sistem de operare | Linux, macOS sau Windows |
| Spațiu pe disc | ~1,5 GB (datele brute M5 au ~450 MB) |
| RAM | ≥ 4 GB (citirea `sales_train_evaluation.csv` și `sell_prices.csv`) |
| Procesor | Prophet rulează în paralel pe 4 procese. Pe mai puține nuclee, rularea durează mai mult |

Toate dependențele sunt fixate la versiuni exacte în `requirements.txt`.

## 2. Instalare

**Pasul 1.** Intrați în folderul proiectului:

```bash
cd ecommerce-demand-inventory-forecast
```

**Pasul 2.** Creați și activați un mediu virtual.

Linux / macOS:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell sau cmd):

```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
```

**Pasul 3.** Instalați dependențele:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Verificare rapidă:

```bash
python -c "import prophet, lightgbm, statsmodels, streamlit; print('OK')"
```

> Prophet vine cu backend-ul Stan (cmdstanpy) inclus în wheel, deci nu e nevoie de compilator C++.
> Dacă instalarea eșuează pe Windows, folosiți Python 3.13 pe 64 de biți și reîncercați într-un mediu virtual nou.

## 3. Date

Descărcați setul **M5 Forecasting – Accuracy** de pe Kaggle
(https://www.kaggle.com/competitions/m5-forecasting-accuracy/data). Trebuie să acceptați regulile competiției ca să puteți
descărca fișierele. Copiați aceste 3 fișiere, toate obligatorii, în `data/raw/`:

```
data/raw/
├── calendar.csv
├── sales_train_evaluation.csv   (sau sales_train_validation.csv)
└── sell_prices.csv
```

**Variabile simulate.** M5 nu conține promoții, lead-time sau costuri. Acestea sunt generate sintetic, așa cum permite tema,
și sunt marcate cu prefixul `sim_` în date și cu eticheta „(simulat)” în aplicație:
- `sim_promo_active` și `sim_promo_discount`: promoții în zilele de sărbătoare plus 12% din zile aleator, cu reducere de 10, 15 sau 25%;
- `sim_lead_time_days`: FOODS 2 zile, HOUSEHOLD 4 zile, HOBBIES 5 zile;
- costuri: stocare 50%/an din preț pentru FOODS și 25%/an pentru celelalte categorii, ruptură 35% din preț pe unitate pierdută (`COST_PARAMS` în `src/inventory.py`).

Toată generarea aleatoare folosește `seed = 42`, deci rezultatele sunt reproductibile.

## 4. Rulare

### 4.1 Pipeline-ul complet (date → modele → rezultate)

```bash
cd src
python run_pipeline.py
cd ..
```

Pipeline-ul face, în ordine:
1. **Preprocesare** (doar dacă `data/processed/ecommerce_m5_subset.parquet` nu există): selectează 60 de produse din magazinul CA_1 (20 pe categorie), adaugă calendarul, prețurile și variabilele simulate;
2. **Feature engineering:** lag-uri ≥ 28 de zile, medii mobile, preț efectiv, sărbători;
3. **Etapa 1:** Prophet out-of-sample pe blocuri de 28 de zile (rulează în paralel);
4. **Toate modelele pe 7 ferestre rolling-origin de 28 de zile:** Naive, Seasonal Naive, ARIMA, TSB, Prophet, LightGBM, HistGBM;
5. **Backtest pe ultimele 4 ferestre:** ponderile ansamblului, calibrarea conformal și nivelul de serviciu se aleg doar pe cele 3 ferestre anterioare fiecăreia. Ultima fereastră este testul oficial (25.04 – 22.05.2016);
6. **Tabele comparative, strat de decizie și ablație**, salvate în `data/processed/`.

**Durată:** ~5 minute pe 4 nuclee (măsurat: 4 min 54 s). Mesajele `Yearly seasonality is enabled with less than 730 days`
sunt avertismente normale de la Prophet și pot fi ignorate.

Ca să refaceți și selecția de produse de la zero, ștergeți `data/processed/ecommerce_m5_subset.parquet` înainte de rulare.

### 4.2 Dashboard-ul

Din rădăcina proiectului, cu mediul virtual activ:

```bash
streamlit run app/streamlit_app.py
```

Aplicația se deschide la http://localhost:8501. Dashboard-ul citește doar fișierele din `data/processed/`, deci pipeline-ul
trebuie rulat cel puțin o dată înainte.

| Element | Conținut |
|---|---|
| Bara laterală | categorie, produs, nivel de serviciu („Optim din cost” sau P80/P90/P95), lead-time |
| Indicatori | profil de cerere, MAE, MASE, fill rate, zile de ruptură, cost total, comparate cu ARIMA |
| Tab „Prognoză Cerere” | istoric, cerere reală, prognoza IA-Hybrid cu banda de incertitudine, ARIMA, zile cu promoție (simulate) |
| Tab „Simulare Stoc” | stoc, ROP, stoc de siguranță, comenzi și jurnalul zilnic de recomandări (export CSV) |
| Tab „Analiză Comparativă” | strat de decizie, ablație, backtest, test oficial, calibrare, comparație pe categorii |

## 5. Rezultate așteptate

După rulare, `data/processed/` conține:

| Fișier | Conținut |
|---|---|
| `ecommerce_m5_subset.parquet`, `sku_metadata.csv` | setul de lucru (60 SKU × 730 zile) și profilul ADI/CV² al fiecărui produs |
| `test_predictions.parquet`, `history_context.parquet` | prognozele tuturor modelelor pe test și istoricul pentru grafice |
| `model_comparison_global.csv`, `model_comparison_by_category.csv` | test oficial: MAE, RMSE, sMAPE, MASE, RMSSE, fill rate, stock-out, overstock, cost |
| `backtest_summary.csv`, `backtest_by_window.csv` | aceleași metrici, pe fiecare fereastră și în medie pe 4 ferestre |
| `decision_layer_summary.csv`, `decision_layer_by_window.csv` | stratul de decizie aplicat peste 5 predictori |
| `ablation_summary.csv`, `ablation_by_window.csv` | contribuția fiecărei componente (A0–A4, B) |
| `quantile_calibration.csv`, `ensemble_config.json` | acoperirea cuantilelor, ponderile ansamblului, multiplicatorii conformal, nivelurile de serviciu alese |

Valori de control (verificați că rularea a reprodus rezultatele):

| Verificare | Valoare așteptată |
|---|---|
| ARIMA, MAE pe test (`model_comparison_global.csv`) | 1.2874 |
| IA-Hybrid, MAE pe test | 1.308 |
| Ablație A0, cost total mediu (`ablation_summary.csv`) | 232.41 |
| Ablație A4 (IA-Hybrid complet), cost total mediu | 157.465 |

Rezultatele au fost verificate într-un mediu virtual nou, pornind doar de la cele 3 fișiere brute: ieșirile sunt identice cu
cele din raport. Pe alte versiuni de biblioteci sau pe alt sistem de operare pot apărea diferențe mici, de obicei la a treia zecimală.

## 6. Structura proiectului

```
ecommerce-demand-inventory-forecast/
├── README.md
├── requirements.txt             ← dependențe cu versiuni fixate
├── app/
│   └── streamlit_app.py         ← dashboard interactiv
├── src/
│   ├── preprocessing.py         ← selecție SKU, calendar, prețuri, variabile simulate, ADI/CV²
│   ├── features.py              ← lag-uri ≥ 28, medii mobile, preț efectiv, sărbători
│   ├── models.py                ← baseline-uri, Prophet (Etapa 1), LightGBM/HistGBM (Etapa 2),
│   │                            ← ponderi pe clasă, conformal zilnic și pe lead-time
│   ├── inventory.py             ← metrici, politica (s, S), costuri, evaluarea stocului
│   └── run_pipeline.py          ← punctul de intrare: backtest, strat de decizie, ablație, export
└── data/
    ├── raw/                     ← datele M5 (de descărcat, vezi §3)
    └── processed/               ← generat de pipeline
```

## 7. Probleme frecvente

| Simptom | Cauză și soluție |
|---|---|
| `FileNotFoundError: .../data/raw/sell_prices.csv` | Lipsesc datele brute; vezi §3 |
| `ImportError: Unable to find a usable engine; tried using: 'pyarrow'` | Mediul virtual nu e activ sau `pip install -r requirements.txt` nu a rulat |
| Dashboard-ul dă `FileNotFoundError` pe `data/processed/...` | Rulați mai întâi pipeline-ul (§4.1) |
| `ModuleNotFoundError: No module named 'inventory'` la rularea pipeline-ului | Rulați din `src/` (`cd src && python run_pipeline.py`) |
| Rulare foarte lentă | Prophet folosește 4 procese. Pe mașini cu mai puține nuclee, durata poate crește la 10–15 minute |
| Pe Windows / macOS, pipeline-ul pornește procesele de mai multe ori | Rulați scriptul direct (`python run_pipeline.py`), nu prin import, fiindcă scriptul are deja garda `if __name__ == "__main__"` |
