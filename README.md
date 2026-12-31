# PM2.5 Air Quality Forecasting — Mediterranean Basin (2016–2026)

**Master 1 Data Science · University of Algiers 1 · Academic Year 2026–2027**  
**Model Group:** G14 — Multi-Layer Perceptron (`mlp_pm25`)  
**Team:** MESSAOUDI Assia Maroua · OULD AROUSSI Sabrine Hiba · MEKEDEM Bouchra Imene · MEHENI Samia Ines

---

## 1. Project Overview

This repository implements the complete, leakage-free **Part 1 (EDA & Temporal Diagnostics)**, **Part 2 (Modeling, Validation, Robustness & Ablation)**, and **Part 3 (Statistical Testing & Explainability)** workflow for daily surface **PM2.5 forecasting (µg/m³)** across 80 Mediterranean monitoring stations using the professor-provided shared cleaned dataset (`Data/processed/shared_cleaned_dataset.csv`, 40,393 rows) and unchanged 5-fold cross-validation splits (`folds_temporal.json`, `folds_spatial.json`, `folds_standard.json`).

---

## 2. Headline Results (`mlp_pm25`, Seed = 42)

- **Selected G14 Architecture (50 Optuna-TPE Trials):** `hidden_layer_sizes=(256, 128)`, `activation='relu'`, `solver='adam'`, `learning_rate_init=1e-4`, `alpha=1.0`, `batch_size=256`, `early_stopping=True`, `max_iter=150`, with fold-wise median imputation + Sentinel-5P missingness indicators + `RobustScaler`.
- **5-Fold Temporal CV (Primary):** **RMSE = `10.0558 ± 3.1424 µg/m³`** (95% CI `[7.672, 12.533]`), MAE = `4.6876`, R² = `0.0367`, MASE = `0.9305` — **#1 of 7 benchmarked models**.
- **5-Fold Spatial CV (Unseen Stations):** RMSE = `9.9136 ± 2.0251 µg/m³`, MAE = `4.6630`, R² = `0.0561`; median unseen-station RMSE = **`6.143 µg/m³`** across 71 stations.
- **Diagnostic Random CV & Optimism Gaps:** RMSE = `9.7758 ± 2.1392 µg/m³` (`Random − Temporal = -0.2800 µg/m³`; `Random − Spatial = -0.1378 µg/m³`).
- **Independent Future Test (2025-01-01 to 2026-04-06, n = 9,221):** **RMSE = `6.2932 µg/m³`** `[5.930, 6.786]`, **MAE = `4.2636 µg/m³`** `[4.171, 4.361]`, **R² = `0.1696`**, **sMAPE = `45.98%`**, **MASE = `0.7980`** — **#1 across every metric** (Holm-adjusted paired Wilcoxon *p* ≤ `1.17e-4` vs. Dummy, Lasso, Ridge, HistGradientBoosting, and Extra Trees).
- **Robustness & Explainability:** Training-size plateau reached at **50%**; cross-scheme permutation stability passes all thresholds (**Spearman ρ = 0.81–0.95 > 0.80**, **Top-5 Jaccard = 0.67–1.00 > 0.60**); compact footprint (`0.84 MB`, `36,097` weights, `2.18 µs/sample` inference).

---

## 3. Repository Structure

```text
PM2.5-Air-Quality-Forecasting-main/
├── Data/processed/shared_cleaned_dataset.csv   # Professor-provided cleaned dataset
├── folds/
│   ├── folds_temporal.json                     # Official 5-fold TimeSeriesSplit (1-day gap)
│   ├── folds_spatial.json                      # Official 5-fold GroupKFold by station
│   └── folds_standard.json                     # Official 5-fold diagnostic random CV
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_timeseries.ipynb
│   └── 03_test_models.ipynb                    # Executed Part 2 modeling & verification notebook
├── src/
│   ├── config.py                               # Paths, SEED=42, official protocol constants
│   ├── splits.py                               # Read-only loader & leakage verification for folds
│   ├── mlp_model.py                            # Leakage-free G14 MLP pipeline & search space
│   ├── models.py                               # 7-model benchmark registry
│   ├── tuning.py                               # 50-trial Optuna-TPE search & hyperparameters.csv
│   ├── train.py                                # 3-scheme CV training, results.csv, experiments.csv
│   ├── robustness.py                           # 10%–100% training size, station map, Top-3 HP robustness
│   ├── ablation.py                             # 3-axis controlled ablation (feature/preprocessing/CV)
│   ├── explainability.py                       # Part 3: 10-repeat perm importance (all 7 models), linear CIs, stability & Top-3 local cases
│   ├── statistical_tests.py                    # Part 3: Paired Wilcoxon, Holm, bootstrap CIs, 10k permutations & optimism gaps
│   └── test_evaluation.py                      # Independent 2025–2026 future test evaluation
├── scripts/
│   ├── run_eda.py
│   ├── run_training.py
│   ├── run_ablation.py
│   ├── run_explicability.py
│   ├── run_evaluation.py
│   └── run_statistical_tests.py                # Part 3 statistical testing runner (reuses saved Part 2 folds/model)
├── Results/                                    # All 9 standardized CSVs (+ Results/consolidated/)
├── figures/                                    # All 300 DPI Part 1, Part 2 & Part 3 figures
├── reports/
│   ├── Part3_Statistical_Testing_and_Explainability_Report.pdf  # Dedicated Part 3 technical report
│   └── Complete_Project_Summary_Report.pdf                      # Complete 10-page project summary (Parts 1–3)
├── Presentation/Oral_Defense_Presentation.pdf  # 15-slide oral defense presentation
├── main.py                                     # Full end-to-end pipeline runner
└── requirements.txt                            # Exact pinned dependency versions
```

---

## 4. Installation & Reproduction

```bash
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### Run the Full Part 2 Pipeline End-to-End

```bash
python main.py
```

### Or Run Stage by Stage

```bash
python -m scripts.run_training       # 50-trial Optuna-TPE + 7-model 3-protocol CV
python -m src.robustness             # Training-size (10%–100%), spatial map, Top-3 HP robustness
python -m scripts.run_ablation       # Controlled 3-axis ablation study
python -m scripts.run_explicability      # Part 3: Permutation importance (all 7 models), linear CIs, stability & Top-3 local cases
python -m scripts.run_evaluation         # Independent 2025–2026 future test evaluation
python -m scripts.run_statistical_tests  # Part 3: Paired Wilcoxon, Holm, 10k permutations & optimism gaps (comparisons.csv)
```
