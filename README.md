# Forecasting the Flow
## AI-Driven Prediction and Optimization of Recycled Water Demand for Global Urban Sustainability

## Overview

This project develops an AI-driven framework that uses a **Gradient Boosting Machine (GBM)** to forecast monthly recycled water demand across seven global cities and optimize sector-level allocation under supply constraints. The framework was validated against real operational data from the **Dublin San Ramon Services District (DSRSD)** — the water utility serving the community that motivated this research.

### Key Results

| Metric | Global Model (7 cities) | DSRSD Local Validation |
|---|---|---|
| R² | **0.995** | **0.8211** |
| MAE | 97.27 MG | 31.46 MG |
| RMSE | 120.23 MG | 39.15 MG |
| Annual error | — | **< 1%** (1,383.92 vs 1,396.01 MG) |
| Validation method | Time-based holdout (2025) | Leave-one-out CV (Mar–Dec 2025) |

---

## Repository Structure

```
recycled-water-ai/
├── src/
│   ├── train.py              # Global GBM training, evaluation, climate scenario
│   └── validate_dsrsd.py     # DSRSD local validation with LOO-CV
├── data/
│   └── global_recycled_water_full_dataset_rounded.csv
├── results/                  # Generated outputs (gitignored)
│   ├── gbm_results.png
│   ├── gbm_predictions.csv
│   ├── figure7_dsrsd_validation.png
│   └── dsrsd_validation_results.csv
├── tests/
│   └── test_model.py         # Pytest unit tests
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/smayna-labs/recycled-water-ai.git
cd recycled-water-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train global model and generate figures
python src/train.py --data data/global_recycled_water_full_dataset_rounded.csv

# 4. Run DSRSD local validation
python src/validate_dsrsd.py

# 5. Run tests
pytest tests/
```

---

## Data

### Global Dataset (`data/global_recycled_water_full_dataset_rounded.csv`)

Monthly recycled water demand for 7 cities, January 2022 – December 2025 (336 records).

| Column | Description |
|---|---|
| `city` | City name |
| `year` | Calendar year (2022–2025) |
| `month` | Calendar month (1–12) |
| `avg_temp_F` | Average monthly temperature in °F (NOAA GSOD) |
| `recycled_demand_MG` | Monthly recycled water demand in million gallons |
| `lag1_demand` | Prior month demand |
| `lag2_demand` | Two months prior demand |
| `lag12_demand` | Same month, prior year demand |

**City data sources:**

| City | Agency | URL |
|---|---|---|
| Singapore | PUB / Ministry of Sustainability | data.gov.sg |
| Dubai | DEWA | dubaipulse.gov.ae |
| Los Angeles | LADWP | data.lacity.org |
| New York | NYC DEP | data.cityofnewyork.us |
| Sydney | Bureau of Meteorology / WaterNSW | bom.gov.au |
| Barcelona | ACA / AMB | aca.gencat.cat |
| Beijing | Beijing Water Authority | bjwater.gov.cn |
| San Ramon–Dublin CA | DSRSD (direct) | dsrsd.com |

Temperature: [NOAA GSOD database](https://www.ncei.noaa.gov/products/land-based-station/global-surface-summary-of-day)

### DSRSD Data

Monthly recycled water production figures for San Ramon–Dublin CA (2025) obtained directly from the Dublin San Ramon Services District. Hardcoded in `validate_dsrsd.py`. Dublin CA temperatures sourced from NOAA historical climate records.

---

## Model Details

### Architecture

- **Algorithm:** `sklearn.ensemble.GradientBoostingRegressor`
- **Features:** `avg_temp_F`, `month`, `year`, `lag1_demand`, `lag2_demand`, `lag12_demand`, `city_enc`
- **Hyperparameters:** `n_estimators=300`, `learning_rate=0.05`, `max_depth=4`, `min_samples_split=5`, `subsample=0.85`, `random_state=42`

### Training Protocol

| Split | Years | Records |
|---|---|---|
| Training | 2022–2024 | 252 |
| Test (held-out) | 2025 | 84 |

Time-based holdout ensures no data leakage — the model never sees 2025 data during training.

### DSRSD Validation Protocol

Leave-one-out cross-validation (LOO-CV) across 10 months (March–December 2025). January and February excluded due to lag feature requirements. LOO-CV used because only one year of DSRSD data is available.

---

## Outputs

Running `src/train.py` produces:
- `results/gbm_results.png` — 5-panel figure: actual vs predicted scatter, feature importance, time series, residuals, +3°F climate scenario
- `results/gbm_predictions.csv` — city/month predictions with residuals and % error

Running `src/validate_dsrsd.py` produces:
- `results/figure7_dsrsd_validation.png` — time series and scatter for DSRSD LOO-CV
- `results/dsrsd_validation_results.csv` — month-by-month predictions vs actuals

---

## Citation

If you use this code or dataset, please cite:

```
Kasibhotla, S. (2026). Forecasting the Flow: AI-Driven Prediction and
Optimization of Recycled Water Demand for Global Urban Sustainability.
```

---

## License

MIT License — see `LICENSE` for details.
