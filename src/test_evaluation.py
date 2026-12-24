"""Final Test Evaluation & Statistical Analysis (Sections 6.4.3 & 7).

Official Protocol Compliance:
- Section 7.3 Statistical tests:
  * Primary: Paired Wilcoxon signed-rank test on fold-level errors (n = 5 folds)
  * Multiple-testing correction: Holm-Bonferroni (alpha = 0.05)
  * Complementary: Bootstrap 95% CI for mean difference (bootstrap_n = 2000) &
    permutation test (n_permutations = 10000; exact sign-flip + Monte Carlo)
  * Effect size: Wilcoxon r (and Cohen's d)
  * Practical relevance threshold: 5% of mean PM2.5 (0.05 relative)
  * Optimism gap rows: optimism_gap_temporal, optimism_gap_spatial
- Exports exact standardized Results/comparisons.csv (30 columns)
- Evaluates final models ONCE on independent future test period (2025-01-01 to 2026-04-06),
  appending future_test rows to Results/results.csv and copying all 9 standardized CSVs
  into Results/consolidated/ per Section 9.3.
"""

import json
import platform
import shutil
import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import norm, wilcoxon
from sklearn.exceptions import ConvergenceWarning

from src.config import (
    BINOME_ID,
    BOOTSTRAP_N,
    COMPARISONS_CSV,
    CONSOLIDATED_DIR,
    FIGURES_DIR,
    MODEL_FAMILY,
    MODEL_GROUP,
    MODEL_ID,
    MODEL_NAME,
    N_PERMUTATIONS,
    RESULTS_DIR,
    SEED,
    SHARED_DATASET_PATH,
    TARGET,
    TEST_START,
)
from src.mlp_model import load_best_mlp_params
from src.models import get_models
from src.train import (
    HARDWARE_STR,
    METRICS_LIST,
    append_standardized_results,
    compute_all_metrics,
    get_model_complexity,
    load_search_time,
    prepare_data,
    select_features,
)


MODEL_DIR = RESULTS_DIR / "models" / MODEL_NAME
PREDICTIONS_DIR = RESULTS_DIR / "predictions" / MODEL_NAME
for d in (MODEL_DIR, PREDICTIONS_DIR, FIGURES_DIR, CONSOLIDATED_DIR):
    d.mkdir(parents=True, exist_ok=True)

FINAL_MODEL_FILE = MODEL_DIR / "mlp_final_model.pkl"
PREDICTIONS_FILE = PREDICTIONS_DIR / "mlp_final_test_predictions.csv"
METRICS_FILE = RESULTS_DIR / "mlp_final_test_metrics.csv"
ALL_TEST_METRICS_FILE = RESULTS_DIR / "all_models_final_test_metrics.csv"
MONTHLY_METRICS_FILE = RESULTS_DIR / "mlp_final_monthly_metrics.csv"
BAND_METRICS_FILE = RESULTS_DIR / "mlp_final_band_metrics.csv"
CONFIGURATION_FILE = RESULTS_DIR / "mlp_final_configuration.json"

TEST_SCATTER_FIG = FIGURES_DIR / "final_test_actual_vs_pred.png"
MONTHLY_FIG = FIGURES_DIR / "monthly_test_performance.png"

COMPARISONS_SCHEMA_COLS = [
    "model_id", "model_group", "comparison_id", "binome_id", "model_a",
    "model_b", "metric", "is_primary_metric", "comparison_type", "horizon_step",
    "train_size", "mean_a", "mean_b", "delta", "delta_ci_lower", "delta_ci_upper",
    "effect_size_type", "effect_size", "p_value", "p_value_corrected",
    "correction_method", "test_used", "n_permutations", "bootstrap_n",
    "significant", "practically_relevant", "practically_relevant_threshold",
    "is_baseline_comparison", "plateau_reached", "notes",
]


def load_dataset():
    df = pd.read_csv(SHARED_DATASET_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=["date", "set", TARGET]).copy()
    df["set"] = df["set"].astype(str).str.strip().str.lower()
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    return df


def split_development_test(df):
    dev = df[df["set"].isin(["training", "validation"])].copy()
    test = df[df["set"] == "test"].copy()
    if dev["date"].max() >= pd.Timestamp(TEST_START) or test["date"].min() < pd.Timestamp(TEST_START):
        raise ValueError("Temporal boundary violation.")
    return dev, test


def bootstrap_diff_ci(a, b, n_bootstrap=BOOTSTRAP_N, seed=SEED):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_bootstrap, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_permutation_pvalue(a, b, n_permutations=N_PERMUTATIONS, seed=SEED):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    obs = abs(float(np.mean(diff)))
    if np.allclose(diff, 0.0):
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, len(diff)))
    perm_means = np.abs((signs * diff).mean(axis=1))
    return float((np.sum(perm_means >= obs) + 1) / (n_permutations + 1))


def wilcoxon_and_r(a, b):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.allclose(diff, 0.0):
        return 1.0, 0.0
    _, p_val = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    # Convert two-sided p-value to approximate |z| / sqrt(N) for Wilcoxon r
    p_clip = float(np.clip(p_val, 1e-300, 1.0))
    z_abs = float(norm.isf(p_clip / 2.0))
    r_val = float(min(1.0, z_abs / np.sqrt(len(diff))))
    sign = -1.0 if np.mean(diff) < 0 else 1.0
    return float(p_val), float(sign * r_val)


def holm_bonferroni(p_values):
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    rmax = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        rmax = max(rmax, val)
        adj[idx] = rmax
    return adj


def build_standardized_comparisons(dev_y_mean, test_preds, y_test):
    """Build exact 30-column Results/comparisons.csv (§7.3 & §6.4.1)."""
    folds_df = pd.read_csv(RESULTS_DIR / "all_models_cv_folds.csv")
    ts_sum_path = RESULTS_DIR / "training_size_sensitivity_summary.csv"
    plateau_reached = False
    if ts_sum_path.exists():
        ts_df = pd.read_csv(ts_sum_path)
        plateau_reached = bool(pd.notna(ts_df["plateau_at_percent"].iloc[0]))

    rel_thresh = 0.05
    abs_thresh = rel_thresh * dev_y_mean
    rows = []
    cid = 1

    # 1) Fold-level paired Wilcoxon + Permutation + Bootstrap Diff CI across schemes
    for proto, scheme_name in [("temporal", "temporal"), ("spatial", "spatial"), ("standard", "random_diagnostic")]:
        sub = folds_df[folds_df["protocol"] == proto]
        ref = sub[sub["model_id"] == MODEL_ID].sort_values("fold")
        for other in sub["model_id"].unique():
            if other == MODEL_ID:
                continue
            oth = sub[sub["model_id"] == other].sort_values("fold")
            is_base = other == "baseline_mean"
            for met_col, met_low in [("RMSE", "rmse"), ("MAE", "mae"), ("R2", "r2")]:
                a = ref[met_col].to_numpy(dtype=float)
                b = oth[met_col].to_numpy(dtype=float)
                delta = float(np.mean(a) - np.mean(b))
                ci_lo, ci_hi = bootstrap_diff_ci(a, b)
                p_w, r_w = wilcoxon_and_r(a, b)
                p_perm = paired_permutation_pvalue(a, b)
                prac = bool(abs(delta) >= abs_thresh) if met_low in {"rmse", "mae"} else bool(abs(delta) >= 0.05)

                # Primary Wilcoxon row
                rows.append(
                    {
                        "model_id": MODEL_ID,
                        "model_group": MODEL_GROUP,
                        "comparison_id": f"C.{scheme_name[:4]}.{cid:02d}",
                        "binome_id": BINOME_ID,
                        "model_a": MODEL_ID,
                        "model_b": other,
                        "metric": met_low,
                        "is_primary_metric": met_low == "rmse",
                        "comparison_type": "paired_wilcoxon",
                        "horizon_step": 1,
                        "train_size": 1.0,
                        "mean_a": float(np.mean(a)),
                        "mean_b": float(np.mean(b)),
                        "delta": delta,
                        "delta_ci_lower": ci_lo,
                        "delta_ci_upper": ci_hi,
                        "effect_size_type": "wilcoxon_r",
                        "effect_size": r_w,
                        "p_value": p_w,
                        "p_value_corrected": np.nan,
                        "correction_method": "holm",
                        "test_used": "wilcoxon",
                        "n_permutations": N_PERMUTATIONS,
                        "bootstrap_n": BOOTSTRAP_N,
                        "significant": False,
                        "practically_relevant": prac,
                        "practically_relevant_threshold": rel_thresh,
                        "is_baseline_comparison": is_base,
                        "plateau_reached": plateau_reached,
                        "notes": f"{scheme_name} 5-fold paired comparison; perm_p={p_perm:.4f}; low power with n=5 folds",
                    }
                )
                cid += 1

    # 2) Paired sample-level Wilcoxon on independent future test set (n = 9,221)
    y_true = np.asarray(y_test, dtype=float)
    ref_ae = np.abs(y_true - test_preds[MODEL_ID])
    for other, pred in test_preds.items():
        if other == MODEL_ID:
            continue
        oth_ae = np.abs(y_true - pred)
        delta = float(np.mean(ref_ae) - np.mean(oth_ae))
        ci_lo, ci_hi = bootstrap_diff_ci(ref_ae, oth_ae, n_bootstrap=BOOTSTRAP_N)
        p_w, r_w = wilcoxon_and_r(ref_ae, oth_ae)
        rows.append(
            {
                "model_id": MODEL_ID,
                "model_group": MODEL_GROUP,
                "comparison_id": f"C.test.{cid:02d}",
                "binome_id": BINOME_ID,
                "model_a": MODEL_ID,
                "model_b": other,
                "metric": "mae",
                "is_primary_metric": False,
                "comparison_type": "paired_wilcoxon",
                "horizon_step": 1,
                "train_size": 1.0,
                "mean_a": float(np.mean(ref_ae)),
                "mean_b": float(np.mean(oth_ae)),
                "delta": delta,
                "delta_ci_lower": ci_lo,
                "delta_ci_upper": ci_hi,
                "effect_size_type": "wilcoxon_r",
                "effect_size": r_w,
                "p_value": p_w,
                "p_value_corrected": np.nan,
                "correction_method": "holm",
                "test_used": "wilcoxon",
                "n_permutations": 0,
                "bootstrap_n": BOOTSTRAP_N,
                "significant": False,
                "practically_relevant": bool(abs(delta) >= abs_thresh),
                "practically_relevant_threshold": rel_thresh,
                "is_baseline_comparison": other == "baseline_mean",
                "plateau_reached": plateau_reached,
                "notes": f"Independent future test 2025-2026 paired absolute error (n={len(ref_ae)})",
            }
        )
        cid += 1

    # 3) Optimism gap rows (§6.4.1)
    mlp_temp = folds_df[(folds_df["model_id"] == MODEL_ID) & (folds_df["protocol"] == "temporal")]["RMSE"].to_numpy()
    mlp_spat = folds_df[(folds_df["model_id"] == MODEL_ID) & (folds_df["protocol"] == "spatial")]["RMSE"].to_numpy()
    mlp_rand = folds_df[(folds_df["model_id"] == MODEL_ID) & (folds_df["protocol"] == "standard")]["RMSE"].to_numpy()

    for gap_type, other_arr, label in [
        ("optimism_gap_temporal", mlp_temp, "random_diagnostic minus temporal RMSE"),
        ("optimism_gap_spatial", mlp_spat, "random_diagnostic minus spatial RMSE"),
    ]:
        delta = float(np.mean(mlp_rand) - np.mean(other_arr))
        rows.append(
            {
                "model_id": MODEL_ID,
                "model_group": MODEL_GROUP,
                "comparison_id": f"C.gap.{cid:02d}",
                "binome_id": BINOME_ID,
                "model_a": f"{MODEL_ID}_random",
                "model_b": f"{MODEL_ID}_{gap_type.split('_')[-1]}",
                "metric": "rmse",
                "is_primary_metric": True,
                "comparison_type": gap_type,
                "horizon_step": 1,
                "train_size": 1.0,
                "mean_a": float(np.mean(mlp_rand)),
                "mean_b": float(np.mean(other_arr)),
                "delta": delta,
                "delta_ci_lower": np.nan,
                "delta_ci_upper": np.nan,
                "effect_size_type": "cohens_d",
                "effect_size": float(delta / np.sqrt(0.5 * (np.var(mlp_rand, ddof=1) + np.var(other_arr, ddof=1)))),
                "p_value": np.nan,
                "p_value_corrected": np.nan,
                "correction_method": "none",
                "test_used": "descriptive_gap",
                "n_permutations": 0,
                "bootstrap_n": BOOTSTRAP_N,
                "significant": False,
                "practically_relevant": bool(abs(delta) >= abs_thresh),
                "practically_relevant_threshold": rel_thresh,
                "is_baseline_comparison": False,
                "plateau_reached": plateau_reached,
                "notes": f"Descriptive optimism gap ({label}); validation sets are not matched across schemes",
            }
        )
        cid += 1

    comp_df = pd.DataFrame(rows)[COMPARISONS_SCHEMA_COLS]
    # Apply Holm-Bonferroni within each (comparison_type, metric, scheme-prefix)
    comp_df["_grp"] = comp_df["comparison_id"].str.slice(0, 6) + "_" + comp_df["metric"]
    for _, grp in comp_df[comp_df["p_value"].notna()].groupby("_grp"):
        adj = holm_bonferroni(grp["p_value"].values)
        comp_df.loc[grp.index, "p_value_corrected"] = adj
        comp_df.loc[grp.index, "significant"] = adj < 0.05
    comp_df = comp_df.drop(columns="_grp")
    comp_df.to_csv(COMPARISONS_CSV, index=False)
    return comp_df


def bootstrap_test_cis(y_true, y_pred, n_bootstrap=BOOTSTRAP_N, seed=SEED):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(yt)
    rmses, maes, r2s = [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        a, b = yt[idx], yp[idx]
        rmses.append(np.sqrt(np.mean((a - b) ** 2)))
        maes.append(np.mean(np.abs(a - b)))
        ss_res = np.sum((a - b) ** 2)
        ss_tot = np.sum((a - np.mean(a)) ** 2)
        r2s.append(1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan)
    return {
        "rmse": (float(np.percentile(rmses, 2.5)), float(np.percentile(rmses, 97.5))),
        "mae": (float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))),
        "r2": (float(np.percentile(r2s, 2.5)), float(np.percentile(r2s, 97.5))),
    }


def plot_final_test_diagnostics(y_true, y_pred, monthly_df):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    res = yt - yp

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    axes[0].scatter(yt, yp, alpha=0.22, s=11, color="#2563EB", edgecolors="none")
    lim = min(65.0, float(np.percentile(yt, 99.5)))
    axes[0].plot([0, lim], [0, lim], color="#DC2626", linestyle="--", linewidth=1.8, label="Perfect fit (y = x)")
    axes[0].set_xlim(0, lim)
    axes[0].set_ylim(0, lim)
    axes[0].set_xlabel("Observed PM2.5 (µg/m³)")
    axes[0].set_ylabel("Predicted PM2.5 (µg/m³)")
    axes[0].set_title("Future Test (2025–2026): Observed vs. Predicted")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(frameon=True)

    clipped = np.clip(res, -25, 35)
    axes[1].hist(clipped, bins=55, color="#059669", alpha=0.84, edgecolor="white", linewidth=0.4)
    axes[1].axvline(0, color="#DC2626", linestyle="--", linewidth=1.5, label="Zero residual")
    axes[1].axvline(float(np.median(res)), color="#111827", linestyle=":", linewidth=1.5, label=f"Median ({np.median(res):.2f})")
    axes[1].set_xlabel("Residual (Observed − Predicted, µg/m³; clipped [-25, 35])")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Future Test Residual Distribution (n = 9,221)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=True)

    plt.suptitle("G14 MLP — Independent Future Test Diagnostics (§6.4.3 & §9.11)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(TEST_SCATTER_FIG, dpi=300, bbox_inches="tight")
    plt.close()

    fig, ax1 = plt.subplots(figsize=(11.2, 4.6))
    x = np.arange(len(monthly_df))
    ax1.plot(x, monthly_df["RMSE"], marker="o", linewidth=2.0, color="#1D4ED8", label="Monthly RMSE (µg/m³)")
    ax1.plot(x, monthly_df["MAE"], marker="s", linewidth=2.0, color="#059669", label="Monthly MAE (µg/m³)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly_df["month"], rotation=35, ha="right", fontsize=8.5)
    ax1.set_ylabel("Error (µg/m³)")
    ax1.set_title("G14 MLP — Monthly Generalization on Independent Future Year (Jan 2025 – Apr 2026)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True)

    ax2 = ax1.twinx()
    ax2.bar(x, monthly_df["n_samples"], alpha=0.16, color="#6B7280")
    ax2.set_ylabel("Observations / Month", color="#4B5563")
    plt.tight_layout()
    plt.savefig(MONTHLY_FIG, dpi=300, bbox_inches="tight")
    plt.close()


def consolidate_standardized_csvs():
    """Copy all 9 official standardized CSVs into Results/consolidated/ (§9.3)."""
    names = [
        "Exploratory_Data.csv",
        "Exploratory_temporal.csv",
        "results.csv",
        "hyperparameters.csv",
        "feature_importance.csv",
        "comparisons.csv",
        "experiments.csv",
        "ablation.csv",
        "ranking_stability.csv",
    ]
    for fn in names:
        src = RESULTS_DIR / fn
        if src.exists():
            shutil.copy2(src, CONSOLIDATED_DIR / fn)


def evaluate_final_test():
    t0 = time.perf_counter()
    print("\n========== G14 MLP - FINAL FUTURE TEST & STATISTICAL COMPARISONS ==========")

    df = load_dataset()
    development, test = split_development_test(df)
    features = select_features(development)
    X_train, y_train = prepare_data(development, features)
    X_test, y_test = prepare_data(test, features)

    best_params = load_best_mlp_params()
    search_t = load_search_time()
    registry = get_models(feature_names=features, mlp_params=best_params, include_tuned=True)

    test_summary_rows = []
    test_preds = {}
    std_test_rows = []
    final_mlp = None
    final_mlp_fit_t = 0.0
    final_mlp_inf_t = 0.0

    for mid, spec in registry.items():
        est = spec["builder"]()
        s = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            est.fit(X_train, y_train)
        fit_t = time.perf_counter() - s

        s = time.perf_counter()
        pred = est.predict(X_test)
        inf_t = time.perf_counter() - s

        m = compute_all_metrics(y_test, pred, y_train=y_train)
        cis = bootstrap_test_cis(y_test, pred)
        n_params, n_trees = get_model_complexity(est)
        test_preds[mid] = pred

        size_mb = np.nan
        if mid == MODEL_ID:
            final_mlp = est
            final_mlp_fit_t = fit_t
            final_mlp_inf_t = inf_t
            joblib.dump(final_mlp, FINAL_MODEL_FILE)
            size_mb = FINAL_MODEL_FILE.stat().st_size / (1024 ** 2)

        test_summary_rows.append(
            {
                "model_id": mid,
                "model_group": spec["model_group"],
                "model_family": spec["model_family"],
                "RMSE": m["rmse"],
                "RMSE_ci95_low": cis["rmse"][0],
                "RMSE_ci95_high": cis["rmse"][1],
                "MAE": m["mae"],
                "MAE_ci95_low": cis["mae"][0],
                "MAE_ci95_high": cis["mae"][1],
                "R2": m["r2"],
                "MAPE": m["mape"],
                "sMAPE": m["smape"],
                "NRMSE": m["nrmse"],
                "MASE": m["mase"],
                "fit_time_sec": fit_t,
                "inference_time_sec": inf_t,
            }
        )
        print(f"  {mid:18s} | Future Test RMSE={m['rmse']:.4f} | MAE={m['mae']:.4f} | R2={m['r2']:.4f} | MASE={m['mase']:.4f}")

        for met_name in METRICS_LIST:
            ci_lo, ci_hi = cis.get(met_name, (np.nan, np.nan))
            std_test_rows.append(
                {
                    "model_id": mid,
                    "model_group": spec["model_group"],
                    "model_family": spec["model_family"],
                    "dataset_split": "future_test",
                    "cv_scheme": "temporal",
                    "cv_purpose": "generalization",
                    "cv_repetition": 0,
                    "cv_fold": -1,
                    "niveau": "global",
                    "metric": met_name,
                    "is_primary": met_name == "rmse",
                    "value": m[met_name],
                    "std": np.nan,
                    "ci_lower": ci_lo,
                    "ci_upper": ci_hi,
                    "n_samples": len(X_test),
                    "train_size": 1.0,
                    "horizon_step": 1,
                    "forecast_origin": str(TEST_START),
                    "baseline_metric_value": m["baseline_mae"],
                    "config_rank": 1 if mid == MODEL_ID else np.nan,
                    "robustness_variant": "reference",
                    "delta_vs_reference": 0.0,
                    "random_state": SEED,
                    "seed_group": "seed_42",
                    "fit_time_sec": fit_t,
                    "search_time_sec": search_t if mid == MODEL_ID else np.nan,
                    "inference_time_sec": inf_t,
                    "model_size_mb": size_mb,
                    "n_parameters": n_params,
                    "n_trees": n_trees,
                    "hardware": HARDWARE_STR,
                    "n_features": len(features),
                    "fold_file": "future_test_2025_2026",
                    "notes": "Independent future test (2025-01-01 to 2026-04-06); never used in CV or tuning",
                }
            )

    append_standardized_results(std_test_rows)
    all_test_df = pd.DataFrame(test_summary_rows).sort_values("RMSE")
    all_test_df.to_csv(ALL_TEST_METRICS_FILE, index=False)

    # Statistical comparisons (Wilcoxon + Holm + Bootstrap + Permutation)
    comp_df = build_standardized_comparisons(float(y_train.mean()), test_preds, y_test)

    # Detailed MLP future test outputs
    y_pred = test_preds[MODEL_ID]
    m_mlp = compute_all_metrics(y_test, y_pred, y_train=y_train)
    cis_mlp = bootstrap_test_cis(y_test, y_pred)
    n_params, _ = get_model_complexity(final_mlp)
    size_bytes = FINAL_MODEL_FILE.stat().st_size

    test_meta = test.loc[X_test.index]
    pd.DataFrame(
        {
            "date": test_meta["date"].values,
            "station_id": test_meta["id"].values,
            "sensor_name": test_meta["sensor_name"].values,
            "actual": y_test.values,
            "predicted": y_pred,
            "error": y_test.values - y_pred,
            "absolute_error": np.abs(y_test.values - y_pred),
        }
    ).to_csv(PREDICTIONS_FILE, index=False)

    # Monthly test breakdown
    mdf = pd.DataFrame({"date": test_meta["date"].values, "actual": y_test.values, "predicted": y_pred})
    mdf["month"] = pd.to_datetime(mdf["date"]).dt.to_period("M").astype(str)
    m_rows = []
    for month, grp in mdf.groupby("month"):
        mm = compute_all_metrics(grp["actual"], grp["predicted"], y_train=y_train)
        m_rows.append({"month": month, "n_samples": len(grp), "RMSE": mm["rmse"], "MAE": mm["mae"], "R2": mm["r2"], "MAPE": mm["mape"]})
    monthly_df = pd.DataFrame(m_rows)
    monthly_df.to_csv(MONTHLY_METRICS_FILE, index=False)

    # Concentration-band breakdown (§5.1 / §6.7.3)
    bdf = pd.DataFrame({"actual": y_test.values, "predicted": y_pred})
    bdf["band"] = pd.cut(bdf["actual"], bins=[-np.inf, 10.0, 25.0, 50.0, np.inf], labels=["Low (<10)", "Medium (10-25)", "High (25-50)", "Extreme (>50)"], right=False)
    b_rows = []
    for band in ["Low (<10)", "Medium (10-25)", "High (25-50)", "Extreme (>50)"]:
        sub = bdf[bdf["band"] == band]
        if sub.empty:
            continue
        bm = compute_all_metrics(sub["actual"], sub["predicted"], y_train=y_train)
        b_rows.append(
            {
                "concentration_band": band,
                "n_samples": len(sub),
                "share_percent": 100.0 * len(sub) / len(bdf),
                "mean_actual": float(sub["actual"].mean()),
                "mean_predicted": float(sub["predicted"].mean()),
                "bias": float((sub["predicted"] - sub["actual"]).mean()),
                "RMSE": bm["rmse"],
                "MAE": bm["mae"],
            }
        )
    band_df = pd.DataFrame(b_rows)
    band_df.to_csv(BAND_METRICS_FILE, index=False)

    plot_final_test_diagnostics(y_test, y_pred, monthly_df)

    final_metrics = {
        "model_id": MODEL_ID,
        "model": MODEL_NAME,
        "model_group": MODEL_GROUP,
        "n_train_samples": len(X_train),
        "n_test_samples": len(X_test),
        "n_features": len(features),
        "RMSE": m_mlp["rmse"],
        "RMSE_ci95_low": cis_mlp["rmse"][0],
        "RMSE_ci95_high": cis_mlp["rmse"][1],
        "MAE": m_mlp["mae"],
        "MAE_ci95_low": cis_mlp["mae"][0],
        "MAE_ci95_high": cis_mlp["mae"][1],
        "R2": m_mlp["r2"],
        "R2_ci95_low": cis_mlp["r2"][0],
        "R2_ci95_high": cis_mlp["r2"][1],
        "MAPE": m_mlp["mape"],
        "sMAPE": m_mlp["smape"],
        "NRMSE": m_mlp["nrmse"],
        "MASE": m_mlp["mase"],
        "fit_time_sec": final_mlp_fit_t,
        "inference_time_sec": final_mlp_inf_t,
        "inference_time_per_sample_us": (final_mlp_inf_t / len(X_test)) * 1e6,
        "model_size_mb": size_bytes / (1024 ** 2),
        "n_parameters": int(n_params),
        "n_iterations": int(final_mlp.named_steps["mlp"].n_iter_),
        "test_start": str(TEST_START),
    }
    pd.DataFrame([final_metrics]).to_csv(METRICS_FILE, index=False)

    with open(CONFIGURATION_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": MODEL_ID,
                "model_group": MODEL_GROUP,
                "seed": SEED,
                "best_parameters": best_params,
                "evaluation": final_metrics,
                "software": {
                    "python": sys.version,
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "sklearn": sklearn.__version__,
                    "joblib": joblib.__version__,
                },
                "hardware": HARDWARE_STR,
            },
            f,
            indent=4,
            default=str,
        )

    consolidate_standardized_csvs()
    print(f"\nSaved {COMPARISONS_CSV} ({len(comp_df)} comparisons), {METRICS_FILE}, and consolidated CSVs ({time.perf_counter()-t0:.2f}s).")
    return final_mlp, final_metrics, monthly_df, band_df


if __name__ == "__main__":
    evaluate_final_test()
